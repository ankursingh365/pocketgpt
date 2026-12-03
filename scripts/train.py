"""Train a PocketGPT model on TinyStories: bf16, gradient accumulation, cosine LR, resumable."""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from pocketgpt.dataset import TokenDataset
from pocketgpt.model import GPT, MODEL_CONFIGS, GPTConfig
from pocketgpt.tokenizer import BPETokenizer

EVAL_BATCH = 16    # fixed for every model, so all runs are scored on the SAME validation windows


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(MODEL_CONFIGS), default="small")
    p.add_argument("--run-name", default=None, help="name for checkpoints/ and logs (default: model name)")
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--pos-encoding", choices=["rope", "learned"], default="rope")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/latest.pt")
    return p.parse_args()


def lr_at(step: int, args) -> float:
    """Linear warmup, then cosine decay from lr down to lr * min_lr_ratio."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
    min_lr = args.lr * args.min_lr_ratio
    return min_lr + (args.lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, args) -> torch.optim.AdamW:
    """AdamW with weight decay on weight matrices (2-D) only, not on norm gains (1-D)."""
    params = list(model.parameters())                     # the tied embedding appears once
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)


@torch.no_grad()
def evaluate(model: GPT, val_ds: TokenDataset, n_batches: int) -> float:
    """Average loss on a FIXED set of validation windows (same seed every time)."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(n_batches):
        x, y = val_ds.get_batch(EVAL_BATCH, generator=gen)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / n_batches


def save_checkpoint(path: Path, model, opt, args, step, tokens_seen, best_val) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "config": asdict(model.cfg), "args": vars(args), "step": step,
                "tokens_seen": tokens_seen, "best_val": best_val}, tmp)
    tmp.replace(path)          # swap in atomically: a crash mid-save can't corrupt the old file


def main() -> None:
    args = get_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    run = args.run_name or args.model
    run_dir = Path("checkpoints") / run
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("results") / "runs" / f"{run}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    meta = json.loads(Path("data/meta.json").read_text())
    chars_per_token = meta["valid"]["chars"] / meta["valid"]["tokens"]   # to convert loss -> bits/char
    tok = BPETokenizer.load(meta["tokenizer"])

    cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size,
                    pos_encoding=args.pos_encoding, **MODEL_CONFIGS[args.model])
    model = GPT(cfg).to("cuda")
    opt = make_optimizer(model, args)
    train_ds = TokenDataset("data/train.bin", args.block_size)
    val_ds = TokenDataset("data/valid.bin", args.block_size)

    step, tokens_seen, best_val = 0, 0, float("inf")
    ckpt_path = run_dir / "latest.pt"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step, tokens_seen, best_val = ckpt["step"], ckpt["tokens_seen"], ckpt["best_val"]
        print(f"Resumed {run} from step {step}")
    elif log_path.exists():
        log_path.unlink()                                  # fresh run -> fresh log

    tokens_per_step = args.micro_batch * args.grad_accum * args.block_size
    print(f"{run}: {model.num_params():,} params | {tokens_per_step:,} tokens/step | "
          f"{args.max_steps:,} steps = {tokens_per_step * args.max_steps / 1e6:.0f}M tokens")

    prompt = torch.tensor([tok.encode("Once upon a time")], device="cuda")
    train_loss_sum, train_loss_n = 0.0, 0
    t_start = t_print = time.perf_counter()
    tokens_at_print = tokens_seen

    try:
        while step < args.max_steps:
            lr = lr_at(step, args)
            for group in opt.param_groups:
                group["lr"] = lr

            # ---- one optimizer step = grad_accum micro-batches
            for _ in range(args.grad_accum):
                x, y = train_ds.get_batch(args.micro_batch)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()      # gradients ADD UP across micro-batches
                train_loss_sum += loss.item()
                train_loss_n += 1
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += tokens_per_step

            # ---- short progress line
            if step % 50 == 0:
                now = time.perf_counter()
                tps = (tokens_seen - tokens_at_print) / (now - t_print)
                eta_min = (args.max_steps - step) * tokens_per_step / tps / 60
                print(f"step {step:5d} | loss {loss.item():.3f} | lr {lr:.2e} | "
                      f"grad {grad_norm:.2f} | {tps:,.0f} tok/s | ETA {eta_min:.1f} min")
                t_print, tokens_at_print = now, tokens_seen

            # ---- evaluation, sample, checkpoint
            if step % args.eval_interval == 0 or step == args.max_steps:
                val_loss = evaluate(model, val_ds, args.eval_batches)
                bpc = val_loss / chars_per_token / math.log(2)
                model.eval()
                sample = tok.decode(model.generate(prompt, 60, temperature=0.8, top_k=50,
                                                   eot_id=tok.eot_id)[0].tolist())
                model.train()
                record = {"step": step, "tokens_seen": tokens_seen,
                          "train_loss": round(train_loss_sum / train_loss_n, 4),
                          "val_loss": round(val_loss, 4), "val_bits_per_char": round(bpc, 4),
                          "lr": lr, "grad_norm": round(grad_norm, 3),
                          "elapsed_min": round((time.perf_counter() - t_start) / 60, 2)}
                with open(log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
                print(f"\n=== step {step} | val loss {val_loss:.3f} | {bpc:.3f} bits/char ===\n"
                      f"{sample}\n")
                train_loss_sum, train_loss_n = 0.0, 0
                best_val = min(best_val, val_loss)
                save_checkpoint(ckpt_path, model, opt, args, step, tokens_seen, best_val)

    except KeyboardInterrupt:
        save_checkpoint(ckpt_path, model, opt, args, step, tokens_seen, best_val)
        print(f"\nStopped at step {step}. Checkpoint saved. Continue with the same command + --resume")
        return

    # Final weights only, in half precision: small file for generation and the app.
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()},
                "config": asdict(cfg)}, run_dir / "final_fp16.pt")
    print(f"Done in {(time.perf_counter() - t_start) / 60:.1f} min. Best val loss {best_val:.4f}")


if __name__ == "__main__":
    main()