"""Post-training weight quantization from scratch: symmetric int-N, per channel or per group."""
from dataclasses import asdict

import torch

from pocketgpt.model import GPT, GPTConfig


def quantize_weight(w: torch.Tensor, bits: int, group_size: int | None = None):
    """w (rows, cols) -> integer codes q and scales, so that w ≈ q * scale.
    One scale per row (group_size=None) or per group of `group_size` weights in a row."""
    qmax = 2 ** (bits - 1) - 1                                    # 127 for 8 bits, 7 for 4 bits
    rows, cols = w.shape
    g = group_size or cols
    assert cols % g == 0, f"{cols} columns are not divisible by group size {g}"
    wg = w.float().reshape(rows, cols // g, g)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax   # (rows, groups, 1)
    q = torch.round(wg / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float() * scale).reshape(q.shape[0], -1)


@torch.no_grad()
def fake_quantize_(model: GPT, bits: int, group_size: int | None = None) -> dict:
    """Replace every 2-D weight IN PLACE with quantize -> dequantize (simulates int-N storage).
    Returns the storage it would need, in bytes."""
    n_weights = n_scales = 0
    for _, p in model.named_parameters():                         # the tied embedding appears once
        if p.dim() == 2:
            q, scale = quantize_weight(p.data, bits, group_size)
            p.data.copy_(dequantize(q, scale))
            n_weights += p.numel()
            n_scales += scale.numel()
    other = sum(p.numel() for p in model.parameters() if p.dim() != 2)
    return {"weights_bytes": n_weights * bits / 8, "scales_bytes": n_scales * 2, "other_bytes": other * 4}


def save_int8(model: GPT, path) -> None:
    """A real int8 checkpoint: int8 codes + float scales (the tied output layer is not stored twice)."""
    state = {}
    for name, t in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        if t.dim() == 2:
            q, scale = quantize_weight(t, 8)
            state[name] = {"q": q, "scale": scale}
        else:
            state[name] = t.float()
    torch.save({"int8_state": state, "config": asdict(model.cfg)}, path)


def load_int8(path, device: str = "cpu") -> GPT:
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    state = {name: dequantize(v["q"], v["scale"]) if isinstance(v, dict) else v
             for name, v in ckpt["int8_state"].items()}
    state["lm_head.weight"] = state["tok_emb.weight"]              # re-tie the output layer
    model.load_state_dict(state)
    return model.to(device).eval()