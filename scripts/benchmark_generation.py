"""Generation speed with and without the KV cache, on GPU and CPU (median of several repeats)."""
import json
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from pocketgpt.generate import generate_tokens, load_model
from pocketgpt.tokenizer import BPETokenizer

CHECKPOINT = "checkpoints/small/final_fp16.pt"
LENGTHS = [64, 128, 256, 480]                      # new tokens (prompt + 480 stays below 512)
REPEATS = 3


def timed(model, prompt, n, use_cache, device) -> tuple[float, list[int]]:
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = list(generate_tokens(model, prompt, n, temperature=0, use_cache=use_cache))  # greedy, no EOT stop
    if device == "cuda":
        torch.cuda.synchronize()
    return len(out) / (time.perf_counter() - t0), out


def measure(model, prompt, n, use_cache, device) -> tuple[float, list[float], list[int]]:
    speeds, out = [], []
    for _ in range(REPEATS):
        speed, out = timed(model, prompt, n, use_cache, device)
        speeds.append(speed)
    return statistics.median(speeds), speeds, out


def main() -> None:
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    prompt = tok.encode("Once upon a time")
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    rows = []
    for device in devices:
        model = load_model(CHECKPOINT, device)
        timed(model, prompt, 32, True, device)                    # warm-up both code paths
        timed(model, prompt, 32, False, device)
        for n in LENGTHS:
            fast, fast_all, out_fast = measure(model, prompt, n, True, device)
            slow, slow_all, out_slow = measure(model, prompt, n, False, device)
            row = {"device": device, "new_tokens": n,
                   "tok_per_s_cache": round(fast, 1), "tok_per_s_no_cache": round(slow, 1),
                   "speedup": round(fast / slow, 2), "identical_output": out_fast == out_slow,
                   "cache_runs": [round(s, 1) for s in fast_all], "no_cache_runs": [round(s, 1) for s in slow_all]}
            rows.append(row)
            print(row)

    Path("results/kv_cache_benchmark.json").write_text(json.dumps(rows, indent=2))

    plt.figure(figsize=(7, 4.5))
    for device in devices:
        r = [x for x in rows if x["device"] == device]
        plt.plot(LENGTHS, [x["tok_per_s_cache"] for x in r], "o-", label=f"{device}, KV cache")
        plt.plot(LENGTHS, [x["tok_per_s_no_cache"] for x in r], "o--", label=f"{device}, no cache")
    plt.xlabel("Tokens generated"); plt.ylabel("Tokens per second (median of 3)")
    plt.yscale("log"); plt.grid(alpha=0.3, which="both"); plt.legend()
    plt.title("Generation speed: KV cache vs recomputing (small model, batch 1)")
    plt.tight_layout(); plt.savefig("results/kv_cache_speedup.png", dpi=150)
    print("Saved results/kv_cache_speedup.png")


if __name__ == "__main__":
    main()