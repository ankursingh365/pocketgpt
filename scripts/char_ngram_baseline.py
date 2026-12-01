"""Character-level uniform / unigram / bigram baselines: our first cross-entropy numbers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from pocketgpt.data import iter_stories

EOT_CHAR = "\x00"  # one stand-in character for <|endoftext|> between stories
RESULTS = Path("results")


def load_text(path: Path, max_chars: int | None) -> str:
    """Join stories (each followed by EOT_CHAR) until max_chars is reached."""
    parts, n = [], 0
    for story in iter_stories(path):
        parts.append(story + EOT_CHAR)
        n += len(story) + 1
        if max_chars and n >= max_chars:
            break
    return "".join(parts)


def to_codepoints(text: str) -> np.ndarray:
    """Fast text -> array of Unicode code points (UTF-32 stores each char in 4 bytes)."""
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-chars", type=int, default=20_000_000)
    args = parser.parse_args()

    train = to_codepoints(load_text(Path("data/tinystories_train.txt"), args.max_train_chars))
    valid = to_codepoints(load_text(Path("data/tinystories_valid.txt"), None))

    # Build the character vocabulary from training data; one extra id for unseen chars.
    vocab = np.unique(train)            # sorted array of distinct code points
    V = len(vocab) + 1
    unk = V - 1

    def encode(cp: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(vocab, cp), 0, len(vocab) - 1)
        return np.where(vocab[idx] == cp, idx, unk).astype(np.int64)

    tr, va = encode(train), encode(valid)
    del train, valid                    # free RAM early (we only have 8 GB)

    # Uniform: every character equally likely.
    uniform_loss = math.log(V)

    # Unigram with add-one (Laplace) smoothing: P(c) = (count(c) + 1) / (N + V).
    uni_counts = np.bincount(tr, minlength=V) + 1.0
    uni_p = uni_counts / uni_counts.sum()
    unigram_loss = float(-np.log(uni_p[va]).mean())

    # Bigram with add-one smoothing: P(c | prev) = (count(prev, c) + 1) / (count(prev) + V).
    pair_ids = tr[:-1] * V + tr[1:]     # encode each (prev, next) pair as one integer
    big_counts = np.bincount(pair_ids, minlength=V * V).reshape(V, V) + 1.0
    big_p = big_counts / big_counts.sum(axis=1, keepdims=True)  # each row sums to 1
    bigram_loss = float(-np.log(big_p[va[:-1], va[1:]]).mean())

    results = {}
    for name, loss in [("uniform", uniform_loss), ("unigram", unigram_loss), ("bigram", bigram_loss)]:
        results[name] = {
            "nats_per_char": round(loss, 4),
            "bits_per_char": round(loss / math.log(2), 4),
            "perplexity_per_char": round(math.exp(loss), 2),
        }
    results["char_vocab_size"] = V
    results["train_chars_used"] = int(len(tr))

    print(json.dumps(results, indent=2))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "baselines_char.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()