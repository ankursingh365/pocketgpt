"""Generation speed with and without the KV cache, on GPU and CPU (median of 5 repeats)."""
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
REPEATS = 5
CPU_THREADS = 6                                    # the laptop's performance cores: much steadier timings


def timed(model, prompt, n, use_cache, device) -> tuple[float, list[int]]:
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = list(generate_tokens(model, prompt, n, temperature=0, use_cache=use_cache))  # greedy, no EOT stop
    if device == "cuda":
        torch.cuda.synchronize()
    return len(out) / (time.perf_counter() - t0), out


def measure(model, prompt, n, use_cache, device) -> dict:
    speeds, out = [], []
    for _ in range(REPEATS):
        speed, out = timed(model, prompt, n, use_cache, device)
        speeds.append(speed)
    return {"median": statistics.median(speeds), "min": min(speeds), "max": max(speeds), "out": out}


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    prompt = tok.encode("Once upon a time")
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    rows = []
    for device in devices:
        model = load_model(CHECKPOINT, device)
        for _ in range(2):                                        # warm-up both code paths
            timed(model, prompt, 32, True, device)
            timed(model, prompt, 32, False, device)
        for n in LENGTHS:
            fast = measure(model, prompt, n, True, device)
            slow = measure(model, prompt, n, False, device)
            row = {"device": device, "new_tokens": n,
                   "tok_per_s_cache": round(fast["median"], 1),
                   "tok_per_s_cache_range": [round(fast["min"], 1), round(fast["max"], 1)],
                   "tok_per_s_no_cache": round(slow["median"], 1),
                   "tok_per_s_no_cache_range": [round(slow["min"], 1), round(slow["max"], 1)],
                   "speedup": round(fast["median"] / slow["median"], 2),
                   "identical_output": fast["out"] == slow["out"]}
            rows.append(row)
            print(row)

    Path("results/kv_cache_benchmark.json").write_text(json.dumps(rows, indent=2))

    plt.figure(figsize=(7, 4.5))
    for device in devices:
        r = [x for x in rows if x["device"] == device]
        for key, style, label in [("tok_per_s_cache", "o-", "KV cache"), ("tok_per_s_no_cache", "o--", "no cache")]:
            med = [x[key] for x in r]
            lo = [m - x[key + "_range"][0] for m, x in zip(med, r)]
            hi = [x[key + "_range"][1] - m for m, x in zip(med, r)]
            plt.errorbar(LENGTHS, med, yerr=[lo, hi], fmt=style, capsize=3, label=f"{device}, {label}")
    plt.xlabel("Tokens generated"); plt.ylabel(f"Tokens per second (median of {REPEATS}, min-max bars)")
    plt.yscale("log"); plt.grid(alpha=0.3, which="both"); plt.legend()
    plt.title("Generation speed: KV cache vs recomputing (small model, batch 1)")
    plt.tight_layout(); plt.savefig("results/kv_cache_speedup.png", dpi=150)
    print("Saved results/kv_cache_speedup.png")


if __name__ == "__main__":
    main()