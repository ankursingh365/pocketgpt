"""Download TinyStories V2: the full validation file and the first N MB of training data."""
import argparse
from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {
    "valid": ("TinyStoriesV2-GPT4-valid.txt", None),   # small file: download it all
    "train": ("TinyStoriesV2-GPT4-train.txt", "limit"),  # big file: only the first N MB
}
EOT = b"<|endoftext|>"
DATA_DIR = Path("data")


def download(url: str, out_path: Path, max_bytes: int | None = None) -> None:
    """Stream a file to disk in 1 MB pieces, stopping after max_bytes (None = whole file)."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()  # stop with a clear error on 404 / network problems
        total = int(r.headers.get("content-length", 0)) or None
        if max_bytes is not None:
            total = min(total, max_bytes) if total else max_bytes
        written = 0
        with open(out_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=out_path.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if max_bytes is not None and written + len(chunk) > max_bytes:
                    chunk = chunk[: max_bytes - written]
                f.write(chunk)
                written += len(chunk)
                bar.update(len(chunk))
                if max_bytes is not None and written >= max_bytes:
                    break


def trim_to_last_story(path: Path) -> None:
    """Cut a partially downloaded file right after its last complete story."""
    with open(path, "rb+") as f:
        f.seek(0, 2)                       # jump to the end to get the file size
        size = f.tell()
        tail_len = min(size, 1 << 20)      # the last separator is within the final 1 MB
        f.seek(size - tail_len)
        tail = f.read()
        cut = tail.rfind(EOT)
        if cut == -1:
            raise RuntimeError("No story boundary found near the end of the file.")
        f.truncate(size - tail_len + cut + len(EOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-mb", type=int, default=600, help="MB of training text to keep")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for split, (filename, mode) in FILES.items():
        out_path = DATA_DIR / f"tinystories_{split}.txt"
        if out_path.exists():
            print(f"{out_path} already exists, skipping.")
            continue
        max_bytes = args.train_mb * 1024**2 if mode == "limit" else None
        download(BASE_URL + filename, out_path, max_bytes)
        if max_bytes is not None:
            trim_to_last_story(out_path)
        print(f"Saved {out_path} ({out_path.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()