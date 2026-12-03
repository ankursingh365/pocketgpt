"""Scaling law: final validation loss vs model size, fitted as L(N) = E + A * N^(-alpha)."""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pocketgpt.model import GPT, MODEL_CONFIGS, GPTConfig

MODELS = ["tiny", "small", "medium", "large", "xl"]
BIGRAM = 3.522


def read_log(model: str) -> list[dict]:
    path = Path(f"results/runs/scale_{model}.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def fit_with_floor(N: np.ndarray, L: np.ndarray) -> tuple[float, float, float]:
    """Fit L = E + A * N^-alpha. For each candidate E, log(L - E) vs log(N) is a straight line."""
    best = None
    for E in np.linspace(0.0, L.min() - 1e-3, 2000):
        slope, intercept = np.polyfit(np.log(N), np.log(L - E), 1)
        pred = E + np.exp(intercept) * N ** slope
        err = float(np.mean((pred - L) ** 2))
        if best is None or err < best[0]:
            best = (err, E, math.exp(intercept), -slope)
    _, E, A, alpha = best
    return E, A, alpha


def main() -> None:
    rows = []
    for m in MODELS:
        log = read_log(m)
        model = GPT(GPTConfig(**MODEL_CONFIGS[m]))
        last = log[-1]
        rows.append({"model": m, "params_total": model.num_params(),
                     "params_non_embedding": model.num_params(non_embedding=True),
                     "tokens": last["tokens_seen"], "val_loss": last["val_loss"],
                     "val_bits_per_char": last["val_bits_per_char"],
                     "train_minutes": last["elapsed_min"],
                     "train_flops": 6 * model.num_params() * last["tokens_seen"],
                     "curve": [(r["tokens_seen"], r["val_loss"]) for r in log]})

    N = np.array([r["params_non_embedding"] for r in rows], dtype=float)
    L = np.array([r["val_loss"] for r in rows])
    E, A, alpha = fit_with_floor(N, L)
    pure_slope, pure_intercept = np.polyfit(np.log(N), np.log(L), 1)     # Kaplan-style, no floor
    predict = lambda n: E + A * n ** (-alpha)

    fit = {"form": "L(N) = E + A * N^-alpha  (N = non-embedding parameters)",
           "E": round(E, 4), "A": round(A, 4), "alpha": round(alpha, 4),
           "pure_power_law_alpha": round(-pure_slope, 4),
           "predicted_loss_50M": round(predict(5e7), 4),
           "predicted_loss_100M": round(predict(1e8), 4),
           "note": "all models trained on the same 155.6M tokens; extrapolation assumes that data budget"}
    print(json.dumps(fit, indent=2))
    for r in rows:
        print(f"{r['model']:7s} N={r['params_non_embedding']:>11,}  val {r['val_loss']:.4f}  "
              f"({r['val_bits_per_char']:.4f} bpc)  fit {predict(r['params_non_embedding']):.4f}  "
              f"{r['train_minutes']:.0f} min")
    Path("results/scaling_fit.json").write_text(
        json.dumps({"fit": fit, "runs": [{k: v for k, v in r.items() if k != "curve"} for r in rows]}, indent=2))

    # ---- Figure 1: final loss vs model size, with the fitted law
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    grid = np.logspace(np.log10(N.min() / 1.5), 8, 200)
    ax1.plot(grid[grid <= N.max()], predict(grid[grid <= N.max()]), color="#4C72B0",
             label=f"fit: {E:.2f} + {A:.1f}·N^-{alpha:.3f}")
    ax1.plot(grid[grid >= N.max()], predict(grid[grid >= N.max()]), "--", color="#4C72B0",
             alpha=0.6, label="extrapolation")
    ax1.scatter(N, L, color="black", zorder=3)
    for r in rows:
        ax1.annotate(r["model"], (r["params_non_embedding"], r["val_loss"]),
                     textcoords="offset points", xytext=(6, 6))
    ax1.axhline(E, color="gray", linestyle=":", label=f"irreducible loss E = {E:.2f}")
    ax1.set_xscale("log")
    ax1.set(xlabel="Non-embedding parameters (log)", ylabel="Final validation loss (nats/token)",
            title="Scaling law: loss vs model size (155.6M tokens each)")
    ax1.grid(alpha=0.3, which="both"); ax1.legend()

    # ---- Figure 2: loss vs training compute, every eval point of every run
    for r in rows:
        flops = [6 * r["params_total"] * t for t, _ in r["curve"]]
        ax2.plot(flops, [l for _, l in r["curve"]], label=r["model"])
    ax2.axhline(BIGRAM, color="gray", linestyle=":", label="token bigram")
    ax2.set_xscale("log")
    ax2.set(xlabel="Training compute (FLOPs ≈ 6·N·tokens, log)", ylabel="Validation loss",
            title="Loss vs compute", ylim=(None, 3.8))
    ax2.grid(alpha=0.3, which="both"); ax2.legend()

    plt.tight_layout()
    plt.savefig("results/scaling_law.png", dpi=150)
    print("Saved results/scaling_law.png")


if __name__ == "__main__":
    main()