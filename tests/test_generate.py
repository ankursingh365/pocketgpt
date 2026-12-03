import torch

from pocketgpt.generate import filter_logits, generate_tokens
from pocketgpt.model import GPT, GPTConfig


def make_model(**overrides) -> GPT:
    torch.manual_seed(0)
    cfg = dict(vocab_size=256, block_size=32, d_model=64, n_layer=2, n_head=4)
    cfg.update(overrides)
    return GPT(GPTConfig(**cfg)).eval()


@torch.no_grad()
def test_kv_cache_gives_identical_logits():
    model = make_model()
    idx = torch.randint(0, 256, (1, 20))
    full, _ = model(idx)                                          # all 20 positions at once
    caches = model.new_kv_cache(1, "cpu")
    first, _ = model(idx[:, :12], caches=caches, start_pos=0)     # prefill 12 tokens
    rest = [model(idx[:, t:t + 1], caches=caches, start_pos=t)[0] for t in range(12, 20)]
    assert torch.allclose(full, torch.cat([first, *rest], dim=1), atol=1e-5)


def test_cached_and_uncached_greedy_generation_match():
    for pos in ["rope", "learned"]:
        model = make_model(pos_encoding=pos)
        prompt = [1, 2, 3, 4, 5]
        with_cache = list(generate_tokens(model, prompt, 25, temperature=0, use_cache=True))
        without = list(generate_tokens(model, prompt, 25, temperature=0, use_cache=False))
        assert with_cache == without, pos


def test_top_p_keeps_smallest_set_reaching_p():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    kept = torch.isfinite(filter_logits(probs.log(), top_p=0.75)).tolist()
    assert kept == [True, True, False, False]                     # 0.5 + 0.3 = 0.8 >= 0.75


def test_top_k_keeps_k_best():
    kept = torch.isfinite(filter_logits(torch.tensor([1.0, 4.0, 3.0, 2.0]), top_k=2)).tolist()
    assert kept == [False, True, True, False]