"""Tokenize TinyStories into flat uint16 token files: data/train.bin and data/valid.bin."""
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pocketgpt.data import iter_stories
from pocketgpt.tokenizer import BPETokenizer, normalize_text

FLUSH_EVERY = 5_000_000          # tokens held in RAM before writing them to disk
DATA = Path("data")


def tokenize_file(tok: BPETokenizer, src: Path, dst: Path) -> dict:
    """Stream stories -> token ids (+ EOT after each story) -> append to a binary file."""
    buffer: list[int] = []
    n_tokens = n_chars = n_stories = 0
    with open(dst, "wb") as f:
        for story in tqdm(iter_stories(src), desc=src.name, unit=" stories"):
            story = normalize_text(story)
            buffer.extend(tok.encode(story))
            buffer.append(tok.eot_id)
            n_chars += len(story)
            n_stories += 1
            if len(buffer) >= FLUSH_EVERY:
                np.array(buffer, dtype=np.uint16).tofile(f)   # append raw 2-byte ints
                n_tokens += len(buffer)
                buffer.clear()
        if buffer:
            np.array(buffer, dtype=np.uint16).tofile(f)
            n_tokens += len(buffer)
    return {"file": dst.name, "stories": n_stories, "tokens": n_tokens, "chars": n_chars,
            "size_mb": round(dst.stat().st_size / 1024**2, 1)}


def main() -> None:
    tok = BPETokenizer.load("assets/tokenizer_4096.json")
    assert tok.vocab_size <= 2**16, "uint16 can only hold ids below 65,536"

    meta = {"tokenizer": "assets/tokenizer_4096.json", "vocab_size": tok.vocab_size,
            "eot_id": tok.eot_id, "dtype": "uint16"}
    for split in ["valid", "train"]:
        start = time.perf_counter()
        info = tokenize_file(tok, DATA / f"tinystories_{split}.txt", DATA / f"{split}.bin")
        info["seconds"] = round(time.perf_counter() - start, 1)
        meta[split] = info
        print(info)

    (DATA / "meta.json").write_text(json.dumps(meta, indent=2))
    Path("results").mkdir(exist_ok=True)
    (Path("results") / "dataset_stats.json").write_text(json.dumps(meta, indent=2))

    # Sanity check: read the first tokens back and decode them.
    ids = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")[:60]
    print("Decoded start of valid.bin:\n", tok.decode(ids.tolist()))


if __name__ == "__main__":
    main()