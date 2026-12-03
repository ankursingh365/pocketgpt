import torch

from pocketgpt.quantize import dequantize, quantize_weight


def test_int8_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.02
    q, scale = quantize_weight(w, 8)
    error = (dequantize(q, scale) - w).abs()
    assert q.abs().max() <= 127
    assert (error <= scale.reshape(64, 1) / 2 + 1e-9).all()       # rounding: at most half a step


def test_fewer_bits_means_more_error():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    errors = [(dequantize(*quantize_weight(w, b)) - w).abs().mean().item() for b in (8, 4, 2)]
    assert errors[0] < errors[1] < errors[2]


def test_groups_protect_against_outliers():
    torch.manual_seed(0)
    w = torch.randn(16, 128)
    w[:, 0] = 50.0                                                  # one huge outlier per row
    per_row = (dequantize(*quantize_weight(w, 4)) - w).abs().mean()
    per_group = (dequantize(*quantize_weight(w, 4, group_size=32)) - w).abs().mean()
    assert per_group < per_row