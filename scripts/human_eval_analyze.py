"""Score the blind human evaluation (run after filling in results/human_eval/ratings.csv)."""
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/human_eval")
CRITERIA = ["grammar", "coherence", "enjoyable"]
SOURCES = ["real", "xl", "small"]


def main() -> None:
    key = json.loads((OUT / "key.json").read_text())
    with open(OUT / "ratings.csv", encoding="utf-8-sig") as f:        # -sig: copes with Excel's BOM
        rows = list(csv.DictReader(f))
    missing = [r["id"] for r in rows if any(not r[c].strip() for c in CRITERIA)]
    if missing:
        raise SystemExit(f"These stories are not fully rated yet: {missing}")

    results = {}
    for source in SOURCES:
        rated = [r for r in rows if key[r["id"]] == source]
        results[source] = {"n": len(rated)}
        for c in CRITERIA:
            scores = [int(r[c]) for r in rated]
            results[source][c] = {"mean": round(statistics.mean(scores), 2),
                                  "std": round(statistics.stdev(scores), 2),
                                  "pct_4_or_5": round(100 * sum(s >= 4 for s in scores) / len(scores), 1)}
    print(json.dumps(results, indent=2))
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    x = np.arange(len(CRITERIA))
    width = 0.27
    plt.figure(figsize=(8, 4.5))
    for i, source in enumerate(SOURCES):
        means = [results[source][c]["mean"] for c in CRITERIA]
        errors = [results[source][c]["std"] / math.sqrt(results[source]["n"]) for c in CRITERIA]
        label = {"real": "real (human-written)", "xl": "xl (26M)", "small": "small (3.4M)"}[source]
        plt.bar(x + (i - 1) * width, means, width, yerr=errors, capsize=4, label=label)
    plt.xticks(x, [c.capitalize() for c in CRITERIA]); plt.ylim(1, 5.3)
    plt.ylabel("Mean rating (1-5), ± standard error")
    plt.title("Blind human evaluation (50 stories)")
    plt.legend(); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig("results/human_eval.png", dpi=150)
    print("Saved results/human_eval/results.json and results/human_eval.png")


if __name__ == "__main__":
    main()