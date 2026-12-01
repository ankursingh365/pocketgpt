"""Random training windows from a flat uint16 token file on disk."""
from pathlib import Path

import numpy as np
import torch


class TokenDataset:
    """Serves (input, target) batches of random windows; never loads the file into RAM."""

    def __init__(self, path: str | Path, block_size: int, device: str = "cuda"):
        self.path = Path(path)
        self.block_size = block_size
        self.device = device
        self.n_tokens = self.path.stat().st_size // 2          # uint16 = 2 bytes per token
        if self.n_tokens <= block_size + 1:
            raise ValueError(f"{self.path} has only {self.n_tokens} tokens")

    def get_batch(self, batch_size: int, generator: torch.Generator | None = None):
        # Re-open the memmap each call: cheap, and stops memory use creeping up over long runs.
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        starts = torch.randint(0, self.n_tokens - self.block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(data[s : s + self.block_size].astype(np.int64))
                         for s in starts.tolist()])
        y = torch.stack([torch.from_numpy(data[s + 1 : s + 1 + self.block_size].astype(np.int64))
                         for s in starts.tolist()])
        if self.device.startswith("cuda"):
            # Pinned (page-locked) memory lets the CPU->GPU copy run asynchronously.
            return x.pin_memory().to(self.device, non_blocking=True), \
                   y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)