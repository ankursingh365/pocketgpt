"""Decoding study: how temperature / top-k / top-p / repetition penalty change generated stories."""
import json
from pathlib import Path

import numpy as np
import torch

from pocketgpt.generate import generate_tokens, load_model
from pocketgpt.tokenizer import BPETokenizer

N_STORIES, MAX_TOKENS = 20, 400
SETTINGS = {
    "greedy":                  dict(temperature=0.0),
    "temp 0.5":                dict(temperature=0.5, top_p=None),
    "temp 1.0 (pure sampling)": dict(temperature=1.0, top_p=None),
    "temp 1.5":                dict(temperature=1.5, top_p=None),
    "top-k 40, temp 0.8":      dict(temperature=0.8, top_k=40, top_p=None),
    "top-p 0.9, temp 0.8":     dict(temperature=0.8, top_p=0.9),
    "top-p 0.9 + rep. 1.2":    dict(temperature=0.8, top_p=0.9, repetition_penalty=1.2),
}


def metrics(stories: list[list[int]]) -> dict:
    bigrams = [tuple(s[i:i + 2]) for s in stories for i in range(len(s) - 1)]
    rep4 = []
    for s in stories:
        grams = [tuple(s[i:i + 4]) for i in range(len(s) - 3)]
        if grams:
            rep4.append(1 - len(set(grams)) / len(grams))
    return {"distinct_2": round(len(set(bigrams)) / max(1, len(bigrams)), 3),
            "repeated_4gram_pct": round(float(np.mean(rep4)) * 100, 2),
            "mean_length_tokens": round(float(np.mean([len(s) for s in stories])), 1)}


def real_stories(eot_id: int, n: int) -> list[list[int]]:
    """The first n complete stories from valid.bin, as the human-written reference."""
    data = np.memmap("data/valid.bin", dtype=np.uint16, mode="r")[:200_000].tolist()
    stories, cur = [], []
    for t in data:
        if t == eot_id:
            if cur:
                stories.append(cur)
            cur = []
        else:
            cur.append(t)
    return stories[1:n + 1]          # skip the first one, which starts mid-story


def main() -> None:
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    model = load_model("checkpoints/small/final_fp16.pt", "cuda" if torch.cuda.is_available() else "cpu")
    prompt = tok.encode("Once upon a time")

    results = {"real TinyStories (reference)": {**metrics(real_stories(tok.eot_id, N_STORIES)),
                                                 "finished_pct": 100.0}}
    examples = ["# Decoding study: one example per setting (prompt: \"Once upon a time\")\n"]
    for name, kw in SETTINGS.items():
        stories, finished = [], 0
        for seed in range(N_STORIES):
            out = list(generate_tokens(model, prompt, MAX_TOKENS, eot_id=tok.eot_id,
                                       generator=torch.Generator().manual_seed(seed), **kw))
            if out and out[-1] == tok.eot_id:
                finished += 1
                out = out[:-1]
            stories.append(prompt + out)
        results[name] = {**metrics(stories), "finished_pct": round(100 * finished / N_STORIES, 1)}
        examples.append(f"## {name}\n\n{tok.decode(stories[0])}\n")
        print(name, results[name])

    Path("results/decoding_study.json").write_text(json.dumps(results, indent=2))
    Path("results/decoding_examples.md").write_text("\n".join(examples), encoding="utf-8")
    print("Saved results/decoding_study.json and results/decoding_examples.md")


if __name__ == "__main__":
    main()