"""Train Hugging Face's BPE on the same data and compare it with ours."""
import json
import time
from itertools import islice

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pocketgpt.data import iter_stories
from pocketgpt.tokenizer import BPETokenizer, normalize_text


def train_stories(max_chars: int = 100_000_000):
    seen = 0
    for story in iter_stories("data/tinystories_train.txt"):
        story = normalize_text(story)
        seen += len(story)
        yield story
        if seen >= max_chars:
            return


def main() -> None:
    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=4096, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    start = time.perf_counter()
    hf.train_from_iterator(train_stories(), trainer=trainer)
    hf_train_time = time.perf_counter() - start

    ours = BPETokenizer.load("assets/tokenizer_4096.json")
    valid = [normalize_text(s) for s in islice(iter_stories("data/tinystories_valid.txt"), 5000)]
    n_chars = sum(len(s) for s in valid)

    t0 = time.perf_counter(); ours_tokens = sum(len(ours.encode(s)) for s in valid); t_ours = time.perf_counter() - t0
    t0 = time.perf_counter(); hf_tokens = sum(len(e.ids) for e in hf.encode_batch(valid)); t_hf = time.perf_counter() - t0

    result = {
        "ours": {"chars_per_token": round(n_chars / ours_tokens, 3), "encode_seconds_5k_stories": round(t_ours, 2)},
        "huggingface": {"chars_per_token": round(n_chars / hf_tokens, 3), "encode_seconds_5k_stories": round(t_hf, 2),
                        "train_seconds": round(hf_train_time, 1)},
    }
    print(json.dumps(result, indent=2))
    with open("results/tokenizer_vs_hf.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()