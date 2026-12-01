import numpy as np
import torch

from pocketgpt.dataset import TokenDataset


def test_targets_are_inputs_shifted_by_one(tmp_path):
    path = tmp_path / "toy.bin"
    np.arange(1000, dtype=np.uint16).tofile(path)      # tokens 0, 1, 2, ..., 999
    ds = TokenDataset(path, block_size=16, device="cpu")

    x, y = ds.get_batch(8, generator=torch.Generator().manual_seed(0))

    assert x.shape == y.shape == (8, 16)
    assert x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])           # y is x shifted left by one
    assert torch.equal(y - x, torch.ones_like(x))     # with 0..999 data, each target = input + 1


def test_same_seed_gives_same_batch(tmp_path):
    path = tmp_path / "toy.bin"
    np.arange(1000, dtype=np.uint16).tofile(path)
    ds = TokenDataset(path, block_size=16, device="cpu")
    a, _ = ds.get_batch(4, generator=torch.Generator().manual_seed(42))
    b, _ = ds.get_batch(4, generator=torch.Generator().manual_seed(42))
    assert torch.equal(a, b)