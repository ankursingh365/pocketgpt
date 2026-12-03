"""Compare each ablation with the baseline (scale_small) and plot the results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pocketgpt.evaluation import evaluate_loss, loss_by_position
from pocketgpt.generate import load_model
from pocketgpt.model import GPT, GPTConfig

RUNS = {
    "baseline (RoPE, ctx 512, vocab 4096)": "scale_small",
    "learned positions": "abl_learned_pos",
    "context 256": "abl_ctx256",
    "vocab 2048": "abl_vocab2048",
    "vocab 8192": "abl_vocab8192",
}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = {}
    for label, run in RUNS.items():
        log = [json.loads(l) for l in Path(f"results/runs/{run}.jsonl").read_text().splitlines()]
        cfg = GPTConfig(**torch.load(f"checkpoints/{run}/final_fp16.pt", map_location="cpu")["config"])
        last = log[-1]
        rows[label] = {"run": run, "params": GPT(cfg).num_params(), "vocab": cfg.vocab_size,
                       "context": cfg.block_size, "val_loss_per_token": last["val_loss"],
                       "val_bits_per_char": last["val_bits_per_char"], "train_minutes": last["elapsed_min"],
                       "curve": [(r["tokens_seen"], r["val_bits_per_char"]) for r in log]}

    base_bpc = rows["baseline (RoPE, ctx 512, vocab 4096)"]["val_bits_per_char"]
    for label, r in rows.items():
        r["bpc_change_vs_baseline_pct"] = round((r["val_bits_per_char"] / base_bpc - 1) * 100, 2)
        print(f"{label:40s} {r['val_bits_per_char']:.4f} bpc  ({r['bpc_change_vs_baseline_pct']:+.2f}%)  "
              f"{r['params'] / 1e6:.2f}M params  {r['train_minutes']:.0f} min")

    # ---- Fair context comparison: both models on the SAME 256-token windows
    m512 = load_model("checkpoints/scale_small/final_fp16.pt", device)
    m256 = load_model("checkpoints/abl_ctx256/final_fp16.pt", device)
    context = {
        "ctx512_model_on_256_windows": round(evaluate_loss(m512, "data/valid.bin", 256, device=device), 4),
        "ctx256_model_on_256_windows": round(evaluate_loss(m256, "data/valid.bin", 256, device=device), 4),
        "ctx512_model_on_512_windows": round(evaluate_loss(m512, "data/valid.bin", 512, device=device), 4),
    }
    print(json.dumps(context, indent=2))
    pos512 = loss_by_position(m512, "data/valid.bin", 512, device=device).numpy()
    pos256 = loss_by_position(m256, "data/valid.bin", 256, device=device).numpy()

    out = {"ablations": {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in rows.items()},
           "context_comparison_nats_per_token": context,
           "loss_by_position_512": {"pos_1": round(float(pos512[0]), 3), "pos_16": round(float(pos512[15]), 3),
                                    "pos_128": round(float(pos512[127]), 3), "pos_256": round(float(pos512[255]), 3),
                                    "pos_512": round(float(pos512[511]), 3)}}
    Path("results/ablations.json").write_text(json.dumps(out, indent=2))

    # ---- Figure 1: bits/char curves for every run
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, r in rows.items():
        ax1.plot([t / 1e6 for t, _ in r["curve"]], [b for _, b in r["curve"]], label=label,
                 linewidth=2.5 if r["run"] == "scale_small" else 1.5)
    ax1.set(xlabel="Tokens seen (millions)", ylabel="Validation bits per character",
            title="Ablations (small model): one change at a time", ylim=(None, 0.8))
    ax1.grid(alpha=0.3); ax1.legend()

    # ---- Figure 2: loss at each position (how much does context help?)
    smooth = lambda a: np.convolve(a, np.ones(8) / 8, mode="valid")
    ax2.plot(np.arange(len(smooth(pos512))) + 4, smooth(pos512), label="context 512 model")
    ax2.plot(np.arange(len(smooth(pos256))) + 4, smooth(pos256), label="context 256 model")
    ax2.set_xscale("log")
    ax2.set(xlabel="Position in window (log)", ylabel="Loss (nats/token)",
            title="Loss by position: later tokens have more context")
    ax2.grid(alpha=0.3, which="both"); ax2.legend()
    plt.tight_layout()
    plt.savefig("results/ablations.png", dpi=150)
    print("Saved results/ablations.json and results/ablations.png")


if __name__ == "__main__":
    main()