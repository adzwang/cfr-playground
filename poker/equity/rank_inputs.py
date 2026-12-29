"""Pool raw Omaha flop rank tables into the same neural inputs as equity --rank-features."""

import torch


def rank_features(ranks: torch.Tensor) -> torch.Tensor:
    """Map integer [..., 1176] ranks to float [..., 18] features on the same device.

    Zero marks blocked draws. An entirely masked hand stays zero so batches
    can contain padding. The caller still needs a live-hand mask for the loss.
    """
    if not ranks.ndim or ranks.shape[-1] != 1176:
        raise ValueError("Expected one rank for each of the 1176 unordered draws")
    if ranks.dtype not in (torch.int32, torch.int64):
        raise TypeError("Pass integer hand ranks before converting features to float")

    valid = ranks != 0
    category = (ranks >> 20).long()
    high = ((ranks >> 16) & 15) - 2
    shape = (*ranks.shape[:-1], 9)
    counts = ranks.new_zeros(shape, dtype=torch.long)
    strength = torch.zeros_like(counts)
    counts.scatter_add_(-1, category, valid.long())
    strength.scatter_add_(-1, category, (high * valid).long())

    draws = counts.sum(-1, keepdim=True).clamp_min(1)
    return torch.cat((counts.float() / draws, strength.float() / (12 * draws)), dim=-1)
