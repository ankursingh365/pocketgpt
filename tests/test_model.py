import math

import torch

from pocketgpt.model import GPT, GPTConfig


def tiny_cfg(**overrides) -> GPTConfig:
    base = dict(vocab_size=256, block_size=32, d_model=64, n_layer=2, n_head=4)
    base.update(overrides)
    return GPTConfig(**base)


def test_output_shapes():
    model = GPT(tiny_cfg())
    idx = torch.randint(0, 256, (3, 32))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 32, 256)
    assert loss.ndim == 0                                   # a single number


def test_initial_loss_is_uniform_guessing():
    """Step 4's sanity check: an untrained model should score about ln(V)."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(d_model=128, n_layer=2, n_head=4, block_size=64))   # V = 4096
    x, y = torch.randint(0, 4096, (4, 64)), torch.randint(0, 4096, (4, 64))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(4096)) < 0.3


def test_causality_future_tokens_cannot_change_the_past():
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    idx = torch.randint(0, 256, (1, 32))
    changed = idx.clone()
    changed[0, 20:] = (changed[0, 20:] + 1) % 256           # edit only positions 20..31
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5)  # earlier predictions unchanged
    assert not torch.allclose(a[:, 20:], b[:, 20:])          # later ones do change


def test_weight_tying_shares_memory():
    model = GPT(tiny_cfg())
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_can_memorize_one_batch():
    """If a model can't overfit a single small batch, something is broken."""
    torch.manual_seed(0)
    for pos in ["rope", "learned"]:
        model = GPT(tiny_cfg(pos_encoding=pos))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        x, y = torch.randint(0, 256, (4, 32)), torch.randint(0, 256, (4, 32))
        for _ in range(200):
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert loss.item() < 1.0, f"{pos}: loss stuck at {loss.item():.2f}"

def test_num_params_and_generate_exist_and_work():
    """train.py relies on these two methods."""
    model = GPT(tiny_cfg()).eval()
    assert model.num_params() > model.num_params(non_embedding=True) > 0
    out = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5, temperature=1.0, top_k=10)
    assert out.shape == (1, 8)                    # 3 prompt tokens + 5 new ones