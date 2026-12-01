"""Run with:  pytest -q"""
import pytest

from pocketgpt.tokenizer import BPETokenizer, normalize_text

TOKENIZER_PATH = "assets/tokenizer_4096.json"


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.load(TOKENIZER_PATH)


@pytest.mark.parametrize("text", [
    "Once upon a time, there was a little girl named Lily.",
    "\u201cHello!\u201d she said \u2014 it\u2019s fun\u2026",
    "Caf\u00e9, 12345, emoji \U0001F600, \u0939\u093f\u0928\u094d\u0926\u0940",
    "",
    "   spaces   and\nnewlines\n\n",
])
def test_roundtrip(tok, text):
    """decode(encode(x)) must give back the (normalized) original text exactly."""
    assert tok.decode(tok.encode(text)) == normalize_text(text)


def test_vocab_size_and_eot(tok):
    assert tok.vocab_size == 4096
    assert tok.eot_id == 4095


def test_ids_in_range(tok):
    ids = tok.encode("The dog ran to the park.")
    assert all(0 <= i < tok.eot_id for i in ids)   # ordinary text never produces the EOT id


def test_common_words_are_single_tokens(tok):
    for word in [" the", " was", " Lily", " happy"]:
        assert len(tok.encode(word)) == 1, word


def test_normalization():
    assert normalize_text("\u201ca\u201d \u2013 b\u2026") == '"a" - b...'


def test_save_load_identical(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    again = BPETokenizer.load(path)
    text = "Tom and Sue played with a red ball."
    assert again.encode(text) == tok.encode(text)