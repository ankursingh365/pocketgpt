"""Plot training runs: loss and bits/char against tokens seen, with the baselines for reference."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

TOKEN_BIGRAM_NATS, TOKEN_BIGRAM_BPC = 3.522, 1.284


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="run names, e.g. small")
    p.add_argument("--out", default="results/training_curves.png")
    args = p.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for run in args.runs:
        rows = [json.loads(line) for line in Path(f"results/runs/{run}.jsonl").read_text().splitlines()]
        tokens_m = [r["tokens_seen"] / 1e6 for r in rows]
        line, = ax1.plot(tokens_m, [r["val_loss"] for r in rows], label=f"{run} (val)")
        ax1.plot(tokens_m, [r["train_loss"] for r in rows], "--", color=line.get_color(),
                 alpha=0.5, label=f"{run} (train)")
        ax2.plot(tokens_m, [r["val_bits_per_char"] for r in rows], label=run)

    ax1.axhline(TOKEN_BIGRAM_NATS, color="gray", linestyle=":", label="token bigram baseline")
    ax1.set(xlabel="Tokens seen (millions)", ylabel="Loss (nats/token)", title="Training and validation loss")
    ax2.axhline(TOKEN_BIGRAM_BPC, color="gray", linestyle=":", label="token bigram (1.284)")
    ax2.set(xlabel="Tokens seen (millions)", ylabel="Bits per character", title="Validation bits per character")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()