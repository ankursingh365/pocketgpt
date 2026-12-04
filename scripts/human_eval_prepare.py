"""Blind human evaluation set: 20 xl stories, 20 small stories and 10 real ones, shuffled and anonymised."""
import csv
import json
import random
import re
from pathlib import Path

import torch

from pocketgpt.data import iter_stories
from pocketgpt.generate import generate_text, load_model
from pocketgpt.tokenizer import BPETokenizer, normalize_text

OUT = Path("results/human_eval")
PLAN = [("xl", 20), ("small", 20), ("real", 10)]
FIRST_SENTENCE = re.compile(r"^(.+?[.!?])\s")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "ratings.csv").exists():
        raise SystemExit("results/human_eval/ratings.csv already exists. Delete it only if you want a NEW set.")

    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    rng = random.Random(0)
    pool = []
    for i, story in enumerate(iter_stories("data/tinystories_valid.txt")):
        if i == 0:
            continue                                   # the first story in the file starts mid-sentence
        story = normalize_text(story)
        match = FIRST_SENTENCE.match(story)
        if match and 200 <= len(story) <= 1500:
            pool.append((match.group(1), story))
        if len(pool) >= 2000:
            break
    chosen = rng.sample(pool, sum(n for _, n in PLAN))

    models = {name: load_model(f"checkpoints/scale_{name}/final_fp16.pt", "cpu") for name in ("xl", "small")}
    items, k = [], 0
    for source, n in PLAN:
        for _ in range(n):
            prompt, real = chosen[k]
            if source == "real":
                text = real
            else:
                text = generate_text(models[source], tok, prompt, max_new_tokens=350, temperature=0.8,
                                     top_p=0.9, repetition_penalty=1.1,
                                     generator=torch.Generator().manual_seed(k))
            items.append({"source": source, "text": text.strip()})
            k += 1
            print(f"{k}/{len(chosen)} ready")

    rng.shuffle(items)
    key, md = {}, ["# Blind story evaluation\n",
                   "Read each story and rate it in ratings.csv. Don't try to guess which are AI-written.\n"]
    with open(OUT / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "grammar", "coherence", "enjoyable", "notes"])
        for i, item in enumerate(items, 1):
            sid = f"S{i:02d}"
            key[sid] = item["source"]
            md.append(f"## {sid}\n\n{item['text']}\n")
            writer.writerow([sid, "", "", "", ""])
    (OUT / "stories.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps(key, indent=2))
    print("Read results/human_eval/stories.md and fill in results/human_eval/ratings.csv. Don't open key.json!")


if __name__ == "__main__":
    main()