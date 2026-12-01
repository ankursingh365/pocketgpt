"""Train the byte-level BPE tokenizer on the first N MB of TinyStories."""
import argparse
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from pocketgpt.data import iter_stories
from pocketgpt.tokenizer import SPLIT_PATTERN, BPETokenizer, normalize_text


def count_chunks(path: Path, max_chars: int) -> Counter:
    """Stream stories and count how often each pre-split chunk appears."""
    counts: Counter[str] = Counter()
    seen = 0
    for story in tqdm(iter_stories(path), desc="counting chunks", unit=" stories"):
        story = normalize_text(story)
        counts.update(SPLIT_PATTERN.findall(story))
        seen += len(story)
        if seen >= max_chars:
            break
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--train-mb", type=int, default=100)
    parser.add_argument("--out", default="assets/tokenizer_4096.json")
    args = parser.parse_args()

    counts = count_chunks(Path("data/tinystories_train.txt"), args.train_mb * 1_000_000)
    print(f"{len(counts):,} distinct chunks, {sum(counts.values()):,} chunks in total")

    start = time.perf_counter()
    tok = BPETokenizer.train(counts, args.vocab_size)
    print(f"Trained {tok.vocab_size} tokens in {time.perf_counter() - start:.1f} s")

    tok.save(args.out)
    print(f"Saved to {args.out}")
    print("First 15 merges:", [tok.token_str(256 + i) for i in range(15)])
    print("Last 15 merges :", [tok.token_str(tok.vocab_size - 16 + i) for i in range(15)])


if __name__ == "__main__":
    main()