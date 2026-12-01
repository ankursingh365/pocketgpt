"""Measure each model size on the GPU: parameters, largest micro-batch that fits, speed."""
import json
import math
import time
from pathlib import Path

import torch

from pocketgpt.dataset import TokenDataset
from pocketgpt.model import GPT, MODEL_CONFIGS, GPTConfig

VRAM_LIMIT_GB = 5.5               # leave ~0.5 GB headroom for Windows and the display
CANDIDATE_BATCHES = [64, 32, 16, 8, 4]


def train_steps(model, ds, batch_size: int, steps: int = 3):
    """Run real training steps; return (peak VRAM GB, seconds per step, last loss)."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)   # its state also uses VRAM
    torch.cuda.reset_peak_memory_stats()
    times, loss = [], None
    for i in range(steps + 1):                            # first step is a warm-up, not timed
        x, y = ds.get_batch(batch_size)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i > 0:
            times.append(time.perf_counter() - t0)
    del opt
    return torch.cuda.max_memory_allocated() / 1024**3, sum(times) / len(times), loss.item()


def main() -> None:
    ds = TokenDataset("data/train.bin", block_size=512, device="cuda")
    rows = []
    for name, overrides in MODEL_CONFIGS.items():
        cfg = GPTConfig(**overrides)
        model = GPT(cfg).to("cuda")
        estimate = 12 * cfg.d_model**2 * cfg.n_layer + cfg.vocab_size * cfg.d_model

        # Loss of the untrained model on real data: should be close to ln(4096) = 8.32.
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, init_loss = model(*ds.get_batch(8))

        best = None
        for bs in CANDIDATE_BATCHES:
            try:
                peak_gb, sec, _ = train_steps(model, ds, bs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
            if peak_gb <= VRAM_LIMIT_GB:
                best = (bs, peak_gb, sec)
                break
            torch.cuda.empty_cache()

        row = {
            "name": name, **overrides,
            "params_total": model.num_params(),
            "params_non_embedding": model.num_params(non_embedding=True),
            "formula_estimate": estimate,
            "init_loss": round(init_loss.item(), 3),
        }
        if best:
            bs, peak_gb, sec = best
            row.update({"max_micro_batch": bs, "peak_vram_gb": round(peak_gb, 2),
                        "sec_per_step": round(sec, 3),
                        "tokens_per_sec": int(bs * 512 / sec)})
        rows.append(row)
        print(json.dumps(row))
        del model
        torch.cuda.empty_cache()

    Path("results").mkdir(exist_ok=True)
    Path("results/model_sizes.json").write_text(json.dumps(rows, indent=2))
    print(f"\nln(4096) = {math.log(4096):.3f}  <- every init_loss should be close to this")


if __name__ == "__main__":
    main()