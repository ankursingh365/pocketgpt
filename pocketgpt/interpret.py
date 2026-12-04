"""Look inside the model: attention weights for every layer and head, and head-type scores."""
import math

import torch
import torch.nn.functional as F

from pocketgpt.model import GPT, apply_rope


@torch.no_grad()
def forward_with_attention(model: GPT, idx: torch.Tensor):
    """The same computation as model(idx), but the attention weights are computed explicitly.
    Returns logits (B, T, V) and a list with one (B, n_head, T, T) weight tensor per layer."""
    B, T = idx.shape
    d = model.cfg.d_model
    x = model.tok_emb(idx)
    if model.pos_emb is not None:
        x = x + model.pos_emb(torch.arange(T, device=idx.device))
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    maps = []
    for block in model.blocks:
        attn = block.attn
        q, k, v = attn.qkv(block.norm1(x)).split(d, dim=-1)
        q = q.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        v = v.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        if attn.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = q @ k.transpose(-2, -1) / math.sqrt(attn.head_dim)
        weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        maps.append(weights)
        y = (weights @ v).transpose(1, 2).contiguous().view(B, T, d)
        x = x + attn.proj(y)
        x = x + block.mlp(block.norm2(x))
    return model.lm_head(model.norm_f(x)), maps


@torch.no_grad()
def head_scores(model: GPT, text_tokens: torch.Tensor, seq_len: int = 100, n_random: int = 8,
                seed: int = 0, device: str = "cuda") -> dict:
    """Score every (layer, head) for three well-known behaviours. Matrices have shape (n_layer, n_head)."""
    model.eval()
    # Previous-token and first-token attention, measured on real text.
    _, maps = forward_with_attention(model, text_tokens.to(device))
    previous = torch.stack([m.diagonal(offset=-1, dim1=-2, dim2=-1).mean(dim=(0, 2)) for m in maps])
    first = torch.stack([m[:, :, 1:, 0].mean(dim=(0, 2)) for m in maps])

    # Induction: a random token sequence repeated twice: [A B C ... | A B C ...].
    gen = torch.Generator().manual_seed(seed)
    rand = torch.randint(0, model.cfg.vocab_size - 1, (n_random, seq_len), generator=gen)   # no EOT id
    rep = torch.cat([rand, rand], dim=1).to(device)
    logits, maps = forward_with_attention(model, rep)
    # In the second copy, position t should attend to t - seq_len + 1 (the token AFTER the earlier match).
    induction = torch.stack([m.diagonal(offset=-(seq_len - 1), dim1=-2, dim2=-1)[..., 1:].mean(dim=(0, 2))
                             for m in maps])
    loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), rep[:, 1:], reduction="none")
    return {"previous_token": previous.cpu(), "first_token": first.cpu(), "induction": induction.cpu(),
            "repeat_loss_first_half": loss[:, : seq_len - 1].mean().item(),     # random: unpredictable
            "repeat_loss_second_half": loss[:, seq_len:].mean().item()}         # copyable via induction