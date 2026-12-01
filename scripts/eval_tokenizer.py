"""Measure the tokenizer on the validation set: compression, story lengths in tokens, speed."""
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pocketgpt.data import iter_stories
from pocketgpt.tokenizer import BPETokenizer, normalize_text

WORD_RE = re.compile(r"[A-Za-z']+")
RESULTS = Path("results")


def main() -> None:
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    stories = [normalize_text(s) for s in iter_stories("data/tinystories_valid.txt")]

    start = time.perf_counter()
    encoded = [tok.encode(s) for s in tqdm(stories, desc="encoding")]
    elapsed = time.perf_counter() - start

    n_chars = sum(len(s) for s in stories)
    n_words = sum(len(WORD_RE.findall(s)) for s in stories)
    n_tokens = sum(len(e) for e in encoded)
    lengths = np.array([len(e) + 1 for e in encoded])          # +1 for the EOT token
    roundtrip_failures = sum(tok.decode(e) != s for e, s in zip(encoded, stories))

    stats = {
        "vocab_size": tok.vocab_size,
        "chars_per_token": round(n_chars / n_tokens, 3),
        "tokens_per_word": round(n_tokens / n_words, 3),
        "tokens_per_story": {"median": int(np.median(lengths)), "p95": int(np.percentile(lengths, 95)),
                             "max": int(lengths.max())},
        "pct_stories_fit_512": round(float((lengths <= 512).mean() * 100), 2),
        "pct_stories_fit_256": round(float((lengths <= 256).mean() * 100), 2),
        "roundtrip_failures": int(roundtrip_failures),
        "encode_speed_chars_per_sec": int(n_chars / elapsed),
    }
    print(json.dumps(stats, indent=2))

    example = "Once upon a time, a little dog named Max found a shiny red ball."
    print("Example:", " | ".join(tok.token_str(i) for i in tok.encode(example)))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tokenizer_stats.json").write_text(json.dumps(stats, indent=2))

    plt.figure(figsize=(8, 4.5))
    plt.hist(lengths[lengths < np.percentile(lengths, 99.5)], bins=80, color="#4C72B0")
    plt.axvline(512, color="black", linestyle="--", label=f"context 512 ({stats['pct_stories_fit_512']}% fit)")
    plt.axvline(256, color="gray", linestyle=":", label=f"context 256 ({stats['pct_stories_fit_256']}% fit)")
    plt.xlabel("Tokens per story"); plt.ylabel("Number of stories")
    plt.title("Story length in tokens (validation set)"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "tokens_per_story.png", dpi=150)
    print("Saved results/tokens_per_story.png")


if __name__ == "__main__":
    main()