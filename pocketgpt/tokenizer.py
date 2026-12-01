"""Byte-level BPE tokenizer, written from scratch (same family as GPT-2's tokenizer)."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

EOT = "<|endoftext|>"

# --- 1. Normalization: decided from our EDA in step 3 ---------------------------------
_REPLACEMENTS = str.maketrans({
    "\u201c": '"', "\u201d": '"',   # curly double quotes
    "\u2018": "'", "\u2019": "'",   # curly single quotes / apostrophe
    "\u2013": "-", "\u2014": "-",   # en dash, em dash
    "\u2026": "...",                # ellipsis character
    "\u00a0": " ",                  # non-breaking space
})
# Invisible characters: control chars (except \t and \n), zero-width chars, BOM, etc.
_INVISIBLE_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2064\ufeff]")


def normalize_text(text: str) -> str:
    """Make equivalent characters identical so the tokenizer doesn't waste vocabulary."""
    text = unicodedata.normalize("NFC", text)   # e.g. 'e' + accent mark -> single 'é'
    text = text.translate(_REPLACEMENTS)
    return _INVISIBLE_RE.sub("", text)


# --- 2. Pre-splitting: chunks that merges may not cross (GPT-2 style, ASCII classes) ----
SPLIT_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], special_tokens: dict[str, int] | None = None):
        # merges[i] creates token 256 + i, so a token's id is also its merge rank (priority).
        self.merges: dict[tuple[int, int], int] = {pair: 256 + i for i, pair in enumerate(merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in self.merges.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        self.special_tokens = dict(special_tokens or {})
        for tok, idx in self.special_tokens.items():
            self.vocab[idx] = tok.encode("utf-8")
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, chunk_counts: dict[str, int], vocab_size: int, verbose: bool = True) -> "BPETokenizer":
        """Learn merges from {chunk: frequency} until the vocabulary reaches vocab_size."""
        num_merges = vocab_size - 256 - 1           # -1 reserves an id for <|endoftext|>
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        # Count every adjacent pair, weighted by how often its chunk occurs,
        # and remember which chunks contain each pair (so updates are cheap).
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                pair_to_words[pair].add(wi)

        merges: list[tuple[int, int]] = []
        for step in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)   # most frequent pair
            new_id = 256 + step
            merges.append(best)

            # Only chunks containing `best` change: subtract their old pairs, add new ones.
            for wi in pair_to_words.pop(best, set()):
                w, f = words[wi], freqs[wi]
                new_w = _merge(w, best, new_id)
                if new_w == w:                               # stale index, nothing to do
                    continue
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                for pair in zip(new_w, new_w[1:]):
                    pair_counts[pair] += f
                    pair_to_words[pair].add(wi)
                words[wi] = new_w
            pair_counts.pop(best, None)

            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step + 1}/{num_merges}")

        return cls(merges, special_tokens={EOT: 256 + len(merges)})

    # ---------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Among the pairs present, apply the one that was learned EARLIEST.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break                                       # no learned merge applies
            ids = _merge(ids, pair, self.merges[pair])
        if len(self._cache) < 500_000:                      # cap memory use
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Text -> token ids (special tokens are added by the caller, not parsed from text)."""
        ids: list[int] = []
        for chunk in SPLIT_PATTERN.findall(normalize_text(text)):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Token ids -> text. errors='replace' because a model may emit broken byte sequences."""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_str(self, idx: int) -> str:
        """Readable form of one token (for printing/debugging)."""
        return self.vocab[idx].decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- save / load
    def save(self, path: str | Path) -> None:
        data = {
            "type": "byte-level-bpe",
            "pattern": SPLIT_PATTERN.pattern,
            "merges": [list(p) for p in self.merges],       # dict keeps insertion = rank order
            "special_tokens": self.special_tokens,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(p) for p in data["merges"]], data["special_tokens"])