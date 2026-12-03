"""Shared evaluation: validation loss on fixed windows, and loss at each position."""
import torch
import torch.nn.functional as F

from pocketgpt.dataset import TokenDataset

EVAL_BATCH = 16     # fixed for every model, so all runs are scored on the same windows
EVAL_SEED = 0


@torch.no_grad()
def evaluate_loss(model, val_path, block_size: int, n_batches: int = 64,
                  device: str = "cuda", use_bf16: bool = True) -> float:
    """Average next-token loss on a FIXED set of validation windows (same seed every call)."""
    was_training = model.training
    model.eval()
    ds = TokenDataset(val_path, block_size, device)
    gen = torch.Generator().manual_seed(EVAL_SEED)
    total = 0.0
    for _ in range(n_batches):
        x, y = ds.get_batch(EVAL_BATCH, generator=gen)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=use_bf16 and device.startswith("cuda")):
            _, loss = model(x, y)
        total += loss.item()
    model.train(was_training)
    return total / n_batches


@torch.no_grad()
def loss_by_position(model, val_path, block_size: int, n_batches: int = 64,
                     device: str = "cuda") -> torch.Tensor:
    """Mean loss at each position 0..block_size-1: how much does more context help?"""
    model.eval()
    ds = TokenDataset(val_path, block_size, device)
    gen = torch.Generator().manual_seed(EVAL_SEED)
    total = torch.zeros(block_size, device=device)
    for _ in range(n_batches):
        x, y = ds.get_batch(EVAL_BATCH, generator=gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")   # (B, T)
        total += loss.mean(dim=0)
    return (total / n_batches).cpu()