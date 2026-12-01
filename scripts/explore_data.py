"""Exploratory analysis of TinyStories: sizes, story lengths, vocabulary and Zipf's law."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pocketgpt.data import iter_stories

WORD_RE = re.compile(r"[a-z']+")  # a "word" = run of lowercase letters/apostrophes
RESULTS = Path("results")


def analyse(path: Path) -> dict:
    """One streaming pass over the file, collecting counts and per-story lengths."""
    word_counts: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    story_words, story_chars = [], []
    for story in tqdm(iter_stories(path), desc=path.name, unit=" stories"):
        words = WORD_RE.findall(story.lower())
        word_counts.update(words)
        char_counts.update(story)
        story_words.append(len(words))
        story_chars.append(len(story))
    return {
        "word_counts": word_counts,
        "char_counts": char_counts,
        "story_words": np.array(story_words),
        "story_chars": np.array(story_chars),
    }


def summarise(name: str, a: dict) -> dict:
    """Turn raw counts into the numbers we care about."""
    words, chars = a["story_words"], a["story_chars"]
    freqs = np.array(sorted(a["word_counts"].values(), reverse=True))
    coverage = np.cumsum(freqs) / freqs.sum()  # share of all word occurrences covered by top-k words
    non_ascii = {c: n for c, n in a["char_counts"].items() if ord(c) > 127}
    return {
        "split": name,
        "stories": int(len(words)),
        "total_chars": int(chars.sum()),
        "total_words": int(words.sum()),
        "words_per_story": {
            "mean": round(float(words.mean()), 1),
            "median": int(np.median(words)),
            "p95": int(np.percentile(words, 95)),
            "max": int(words.max()),
        },
        "unique_words": len(freqs),
        "words_seen_once": int((freqs == 1).sum()),
        "top_4096_words_coverage_pct": round(float(coverage[min(4095, len(coverage) - 1)]) * 100, 2),
        "unique_chars": len(a["char_counts"]),
        "top_non_ascii_chars": sorted(non_ascii.items(), key=lambda kv: -kv[1])[:10],
    }


def make_plots(a: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    words = a["story_words"]
    freqs = np.array(sorted(a["word_counts"].values(), reverse=True))

    # 1. How long are the stories?
    plt.figure(figsize=(8, 4.5))
    plt.hist(words[words < np.percentile(words, 99.5)], bins=80, color="#4C72B0")
    plt.axvline(np.median(words), color="black", linestyle="--", label=f"median = {int(np.median(words))} words")
    plt.xlabel("Words per story"); plt.ylabel("Number of stories")
    plt.title("TinyStories: story length distribution"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "story_length_hist.png", dpi=150); plt.close()

    # 2. Most common words
    top = a["word_counts"].most_common(25)
    plt.figure(figsize=(9, 4.5))
    plt.bar([w for w, _ in top], [c for _, c in top], color="#4C72B0")
    plt.xticks(rotation=60); plt.ylabel("Count")
    plt.title("25 most common words"); plt.tight_layout()
    plt.savefig(RESULTS / "top_words.png", dpi=150); plt.close()

    # 3. Zipf's law: frequency vs rank on log-log axes
    ranks = np.arange(1, len(freqs) + 1)
    plt.figure(figsize=(6, 4.5))
    plt.loglog(ranks, freqs, color="#4C72B0")
    plt.xlabel("Word rank (log)"); plt.ylabel("Frequency (log)")
    plt.title("Zipf's law in TinyStories"); plt.tight_layout()
    plt.savefig(RESULTS / "zipf.png", dpi=150); plt.close()

    # 4. How many distinct words do we need to cover most of the text?
    coverage = np.cumsum(freqs) / freqs.sum() * 100
    plt.figure(figsize=(7, 4.5))
    plt.semilogx(ranks, coverage, color="#4C72B0")
    k = min(4096, len(coverage))
    plt.axvline(k, color="black", linestyle="--", label=f"top 4,096 words = {coverage[k - 1]:.1f}%")
    plt.xlabel("Vocabulary size (top-k words, log)"); plt.ylabel("% of all word occurrences")
    plt.title("Vocabulary coverage"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "vocab_coverage.png", dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["valid", "train"], default="valid")
    args = parser.parse_args()

    path = Path("data") / f"tinystories_{args.split}.txt"
    a = analyse(path)
    stats = summarise(args.split, a)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"data_stats_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    if args.split == "train":
        make_plots(a)
        print("Plots saved to results/")


if __name__ == "__main__":
    main()