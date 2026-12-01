"""Token-level uniform / unigram / bigram baselines with our tokenizer, in bits per character."""
import json
import math
from pathlib import Path

import numpy as np

CHUNK = 10_000_000   # process the training tokens in pieces to keep RAM low


def main() -> None:
    meta = json.loads(Path("data/meta.json").read_text())
    V = meta["vocab_size"]
    valid_chars = meta["valid"]["chars"]

    train = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
    valid = np.array(np.memmap("data/valid.bin", dtype=np.uint16, mode="r"), dtype=np.int64)

    uni = np.zeros(V, dtype=np.float64)
    big = np.zeros(V * V, dtype=np.float64)              # 4096 x 4096 table, ~134 MB
    for start in range(0, len(train) - 1, CHUNK):
        chunk = train[start : start + CHUNK + 1].astype(np.int64)   # +1 so no pair is lost at the edge
        uni += np.bincount(chunk[:-1], minlength=V)
        big += np.bincount(chunk[:-1] * V + chunk[1:], minlength=V * V)
    big = big.reshape(V, V)
    print(f"Counted {int(uni.sum()):,} training tokens")

    n_pred = len(valid) - 1

    def report(nats_per_token: float) -> dict:
        total_nats = nats_per_token * n_pred
        return {"nats_per_token": round(nats_per_token, 4),
                "perplexity_per_token": round(math.exp(nats_per_token), 2),
                "bits_per_char": round(total_nats / valid_chars / math.log(2), 4)}

    results = {"uniform": report(math.log(V))}

    uni_p = (uni + 1) / (uni.sum() + V)
    results["unigram"] = report(float(-np.log(uni_p[valid[1:]]).mean()))

    # Add-k smoothing: with 4,096 possible next tokens, add-one smoothing gives too much
    # probability to unseen pairs, so we try smaller k as well.
    for k in [1.0, 0.1, 0.01]:
        probs = (big + k) / (big.sum(axis=1, keepdims=True) + k * V)
        results[f"bigram_k{k}"] = report(float(-np.log(probs[valid[:-1], valid[1:]]).mean()))
        del probs

    results["char_bigram_for_reference_bits_per_char"] = 3.2966
    print(json.dumps(results, indent=2))
    Path("results/baselines_token.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()