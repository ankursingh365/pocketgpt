import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)


def attention_by_hand(q, k, v, causal: bool = True):
    """q, k, v: (T, d). Returns the output (T, d) and the attention weights (T, T)."""
    T, d = q.shape
    scores = q @ k.T / math.sqrt(d)                                    # (T, T) match scores
    if causal:
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)  # True above the diagonal
        scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)                            # each row sums to 1
    return weights @ v, weights


def rope(x, positions, base: float = 10000.0):
    """Rotate each pair of dimensions of x (T, d) by an angle proportional to its position."""
    T, d = x.shape
    freqs = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)   # (d/2,) one speed per pair
    angles = positions[:, None].float() * freqs[None, :]                # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[:, 0::2], x[:, 1::2]                                     # the two halves of each pair
    out = torch.empty_like(x)
    out[:, 0::2] = x1 * cos - x2 * sin
    out[:, 1::2] = x1 * sin + x2 * cos
    return out


def main() -> None:
    T, d = 5, 8
    q, k, v = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)

    # 1. The causal mask: zeros above the diagonal, every row sums to 1.
    out, w = attention_by_hand(q, k, v)
    print("1) Causal attention weights (row = query position, column = key position):")
    print(w)
    print("   row sums:", w.sum(dim=-1))

    # 2. Our formula gives the same result as PyTorch's fast fused kernel (used in step 8).
    ref = F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None], is_causal=True)[0, 0]
    print("2) Same as F.scaled_dot_product_attention:", torch.allclose(out, ref, atol=1e-5))

    # 3. Why divide by sqrt(d): the spread of q.k grows with d, and the scaling fixes it.
    for dim in [8, 64, 512]:
        a, b = torch.randn(10_000, dim), torch.randn(10_000, dim)
        raw = (a * b).sum(-1)
        print(f"3) d={dim:3d}: std of q.k = {raw.std():6.2f}   after / sqrt(d) = {(raw / math.sqrt(dim)).std():.2f}")

    # 4. RoPE: the score depends only on the DISTANCE between the two positions.
    qv, kv = torch.randn(1, 64), torch.randn(1, 64)

    def score(pos_q: int, pos_k: int) -> float:
        return (rope(qv, torch.tensor([pos_q])) @ rope(kv, torch.tensor([pos_k])).T).item()

    print(f"4) RoPE score  q@2,k@5 = {score(2, 5):.4f}   q@102,k@105 = {score(102, 105):.4f}"
          f"   q@2,k@9 = {score(2, 9):.4f}")


if __name__ == "__main__":
    main()