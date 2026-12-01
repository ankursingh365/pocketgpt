"""Reading TinyStories files without loading them into memory."""
from collections.abc import Iterator
from pathlib import Path

EOT = "<|endoftext|>"  # separator between stories in the TinyStories files


def iter_stories(path: str | Path, chunk_size: int = 1 << 20) -> Iterator[str]:
    """Yield one story at a time from a TinyStories text file.

    The file is read in chunks (1 MB by default), so memory use stays small
    no matter how large the file is.
    """
    buffer = ""
    with open(path, encoding="utf-8") as f:
        while chunk := f.read(chunk_size):
            buffer += chunk
            # Everything before the last separator is a complete story;
            # the piece after it may be cut off, so we keep it for the next chunk.
            *complete, buffer = buffer.split(EOT)
            for story in complete:
                story = story.strip()
                if story:
                    yield story
    if buffer.strip():  # last story if the file doesn't end with a separator
        yield buffer.strip()