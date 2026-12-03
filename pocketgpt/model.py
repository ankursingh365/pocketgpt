"""PocketGPT: a small decoder-only Transformer (GPT), written from scratch."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- config
@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 512            # maximum context length (tokens)
    d_model: int = 256               # width of the residual stream
    n_layer: int = 8                 # number of Transformer blocks
    n_head: int = 8                  # attention heads per block
    pos_encoding: str = "rope"       # "rope" or "learned" (compared in step 12)
    rope_base: float = 10000.0

    def __post_init__(self):
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        assert self.head_dim % 2 == 0, "RoPE rotates pairs, so head_dim must be even"
        assert self.pos_encoding in ("rope", "learned")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def d_ff(self) -> int:
        """SwiGLU hidden size: 8/3 * d_model, rounded up to a multiple of 64 (GPU-friendly)."""
        return 64 * math.ceil(8 * self.d_model / 3 / 64)


# The model family for the scaling study (step 11).
MODEL_CONFIGS = {
    "tiny":   dict(d_model=128, n_layer=4,  n_head=4),
    "small":  dict(d_model=192, n_layer=6,  n_head=6),
    "medium": dict(d_model=256, n_layer=8,  n_head=8),
    "large":  dict(d_model=384, n_layer=8,  n_head=8),
    "xl":     dict(d_model=448, n_layer=10, n_head=8),
}


# --------------------------------------------------------------------------- building blocks
class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g   -- rescale each token vector to a standard size."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # learned gain g, starts at 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()                                # compute in float32 for stability
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x32.type_as(x) * self.weight


def rope_tables(head_dim: int, max_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin of angle = position * theta_i for every position and dimension pair."""
    theta = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # (head_dim/2,)
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), theta)          # (max_len, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (even, odd) pair of x by its position's angle.  x: (B, n_head, T, head_dim)."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]                                 # (B, h, T, head_dim/2)
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)                                          # re-interleave the pairs


class KVCache:
    """Preallocated keys/values for one layer: (batch, n_head, max_len, head_dim)."""

    def __init__(self, batch_size: int, n_head: int, max_len: int, head_dim: int, device, dtype):
        self.k = torch.zeros(batch_size, n_head, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)   # W_Q, W_K, W_V in one matmul
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)      # W_O: mixes the heads
        self.use_rope = cfg.pos_encoding == "rope"

    def forward(self, x, cos, sin, cache: KVCache | None = None, start_pos: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)                           # each (B, T, C)
        # Split the width into heads: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)      # position enters here
        if cache is not None:
            assert T == 1 or start_pos == 0, "prefill must start at position 0"
            cache.k[:B, :, start_pos:start_pos + T] = k                  # store the new keys/values...
            cache.v[:B, :, start_pos:start_pos + T] = v
            k = cache.k[:B, :, :start_pos + T]                           # ...and attend over everything so far
            v = cache.v[:B, :, :start_pos + T]
        # Several queries at once (training / prompt prefill) need the causal mask.
        # A single new query may look at every earlier position, so no mask is needed.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                 # concatenate the heads
        return self.proj(y)


class SwiGLU(nn.Module):
    """MLP(x) = W2( SiLU(W1 x) * W3 x )"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)   # gate branch
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)   # value branch
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)   # back to d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    """One Transformer block: communicate (attention), then compute (MLP); pre-norm + residuals."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache: KVCache | None = None, start_pos: int = 0):
        x = x + self.attn(self.norm1(x), cos, sin, cache, start_pos)
        x = x + self.mlp(self.norm2(x))
        return x


# --------------------------------------------------------------------------- the full model
class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos_encoding == "learned" else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # weight tying: one shared (V, d) matrix

        cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)   # moves to GPU with the model,
        self.register_buffer("rope_sin", sin, persistent=False)   # but isn't saved in checkpoints

        self.apply(self._init_weights)
        # Scale down the layers that write INTO the residual stream, so the sum of
        # 2 * n_layer contributions doesn't grow too large at initialization.
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                caches: list[KVCache] | None = None, start_pos: int = 0):
        """idx: (B, T) token ids starting at absolute position start_pos.
        Returns logits (B, T, V) and, if targets are given, the loss."""
        B, T = idx.shape
        if start_pos + T > self.cfg.block_size:
            raise ValueError(f"positions up to {start_pos + T} exceed block_size {self.cfg.block_size}")

        x = self.tok_emb(idx)                                            # (B, T, d)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(start_pos, start_pos + T, device=idx.device))
        cos = self.rope_cos[start_pos:start_pos + T]                     # rotation angles for THESE positions
        sin = self.rope_sin[start_pos:start_pos + T]
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if caches is None else caches[i], start_pos)
        logits = self.lm_head(self.norm_f(x))                            # (B, T, V)

        loss = None
        if targets is not None:
            # Flatten so every position is one classification over V tokens.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    def new_kv_cache(self, batch_size: int, device, dtype=torch.float32) -> list[KVCache]:
        """One empty cache per layer, big enough for the full context."""
        return [KVCache(batch_size, self.cfg.n_head, self.cfg.block_size, self.cfg.head_dim, device, dtype)
                for _ in range(self.cfg.n_layer)]

    def num_params(self, non_embedding: bool = False) -> int:
        """Parameter count (the tied embedding is counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, eot_id: int | None = None) -> torch.Tensor:
        """Simple sampling loop used for the samples printed during training
        (the full-featured, KV-cached version lives in pocketgpt/generate.py)."""
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]                      # never exceed the context
            logits, _ = self(context)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)   # only the last position
            if top_k is not None:
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits[logits < kth_best] = float("-inf")                # keep only the top k tokens
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eot_id is not None and (next_id == eot_id).all():
                break
        return idx