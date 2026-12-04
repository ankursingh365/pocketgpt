import torch

from pocketgpt.interpret import forward_with_attention, head_scores
from pocketgpt.model import GPT, GPTConfig


def make(pos: str = "rope") -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=256, block_size=64, d_model=64, n_layer=2, n_head=4,
                         pos_encoding=pos)).eval()


def test_same_logits_as_the_normal_forward_pass():
    for pos in ["rope", "learned"]:
        model = make(pos)
        idx = torch.randint(0, 256, (2, 40))
        with torch.no_grad():
            expected, _ = model(idx)
        logits, maps = forward_with_attention(model, idx)
        assert torch.allclose(logits, expected, atol=1e-5)
        assert len(maps) == 2 and maps[0].shape == (2, 4, 40, 40)


def test_attention_rows_sum_to_one_and_are_causal():
    _, maps = forward_with_attention(make(), torch.randint(0, 256, (1, 16)))
    w = maps[0][0]                                           # (n_head, T, T)
    assert torch.allclose(w.sum(-1), torch.ones(4, 16), atol=1e-5)
    assert torch.all(w.triu(diagonal=1) == 0)


def test_head_scores_shapes():
    s = head_scores(make(), torch.randint(0, 256, (2, 32)), seq_len=20, n_random=2, device="cpu")
    assert s["induction"].shape == s["previous_token"].shape == (2, 4)