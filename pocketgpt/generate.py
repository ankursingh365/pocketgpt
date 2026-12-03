"""Text generation: temperature, top-k, top-p, repetition penalty, and KV-cached decoding."""
from collections.abc import Iterator

import torch

from pocketgpt.model import GPT, GPTConfig


def load_model(path: str, device: str = "cuda") -> GPT:
    """Load a checkpoint (final_fp16.pt or latest.pt) as a float32 model in eval mode."""
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    return model.to(device).eval()


def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """logits: (vocab,). Tokens outside the allowed set get -inf (probability 0)."""
    if top_k:
        kth_best = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        mass_before = torch.cumsum(probs, dim=-1) - probs     # probability of all better tokens
        sorted_logits = sorted_logits.masked_fill(mass_before > top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, order, sorted_logits)
    return logits


def apply_repetition_penalty(logits: torch.Tensor, recent_ids: list[int], penalty: float) -> torch.Tensor:
    """Make recently used tokens less likely (CTRL-style): shrink their logits by `penalty`."""
    if penalty == 1.0 or not recent_ids:
        return logits
    idx = torch.tensor(sorted(set(recent_ids)), device=logits.device)
    logits = logits.clone()
    vals = logits[idx]
    logits[idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def sample(logits: torch.Tensor, temperature: float, top_k, top_p, generator=None) -> int:
    if temperature <= 0:                                       # greedy: always the single best token
        return int(torch.argmax(logits))
    logits = filter_logits(logits / temperature, top_k, top_p)
    probs = torch.softmax(logits, dim=-1).cpu()                # sample on CPU: same result on any device
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate_tokens(model: GPT, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.8,
                    top_k: int | None = None, top_p: float | None = 0.9, repetition_penalty: float = 1.0,
                    repetition_window: int = 64, eot_id: int | None = None, use_cache: bool = True,
                    generator: torch.Generator | None = None) -> Iterator[int]:
    """Yield new token ids one at a time (so an app can stream them)."""
    device = next(model.parameters()).device
    block = model.cfg.block_size
    ids = list(prompt_ids)[-block:]
    caches = model.new_kv_cache(1, device) if use_cache else None

    def run(tokens: list[int], start_pos: int) -> torch.Tensor:
        logits, _ = model(torch.tensor([tokens], device=device), caches=caches, start_pos=start_pos)
        return logits[0, -1].float()                            # logits for the next token

    if use_cache:
        logits, pos = run(ids, 0), len(ids)                     # prefill: whole prompt at once

    for _ in range(max_new_tokens):
        if not use_cache:
            logits = run(ids[-block:], 0)                       # recompute everything, every step
        logits = apply_repetition_penalty(logits, ids[-repetition_window:], repetition_penalty)
        next_id = sample(logits, temperature, top_k, top_p, generator)
        yield next_id
        if eot_id is not None and next_id == eot_id:
            return
        ids.append(next_id)
        if use_cache:
            if pos == block:                                    # context full: keep the last half, rebuild
                ids = ids[-(block // 2):]
                logits, pos = run(ids, 0), len(ids)
            else:
                logits = run([next_id], pos)                    # decode: ONE token, cached past
                pos += 1


def generate_text(model: GPT, tok, prompt: str, max_new_tokens: int = 400, **kwargs) -> str:
    prompt_ids = tok.encode(prompt)
    new_ids = [i for i in generate_tokens(model, prompt_ids, max_new_tokens, eot_id=tok.eot_id, **kwargs)
               if i != tok.eot_id]
    return tok.decode(prompt_ids + new_ids)