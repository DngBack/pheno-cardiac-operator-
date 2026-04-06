"""
Sparse supervision utilities.

Provides a DataLoader collate wrapper and a standalone masking function
for the sparse supervision experiment (Table 2 / Figure 5).

Usage
-----
from src.utils.sparse_masking import mask_phenotype_labels

# In a training step:
phen_labels_masked = mask_phenotype_labels(phen_labels, supervision_ratio=0.25)
"""

import torch
import numpy as np
from typing import Dict, Optional


def make_spatial_mask(
    H: int,
    W: int,
    ratio: float,
    device: torch.device = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Create a random binary spatial mask with given supervision ratio.

    Args:
        H, W   : spatial dimensions
        ratio  : fraction of pixels that are supervised (1.0 = all)
        device : torch device
        seed   : optional random seed for reproducibility

    Returns:
        mask : [H, W]  float tensor with values in {0, 1}
    """
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)
    else:
        gen = None

    flat = torch.zeros(H * W)
    n_supervised = max(1, int(ratio * H * W))
    perm = torch.randperm(H * W, generator=gen)[:n_supervised]
    flat[perm] = 1.0
    mask = flat.view(H, W)
    if device is not None:
        mask = mask.to(device)
    return mask


def make_batch_spatial_mask(
    B: int,
    H: int,
    W: int,
    ratio: float,
    device: torch.device = None,
    shared: bool = True,
) -> torch.Tensor:
    """
    Create a spatial supervision mask for a batch.

    Args:
        B      : batch size
        H, W   : spatial dimensions
        ratio  : supervision ratio
        device : target device
        shared : if True, same mask for all samples in the batch

    Returns:
        mask : [B, H, W] or [1, H, W] (if shared=True)
    """
    if shared:
        mask = make_spatial_mask(H, W, ratio, device=device)
        return mask.unsqueeze(0)  # [1, H, W] — broadcasts over batch
    else:
        masks = torch.stack([make_spatial_mask(H, W, ratio, device=device) for _ in range(B)])
        return masks  # [B, H, W]


def mask_phenotype_labels(
    phen_labels: Dict[str, Optional[torch.Tensor]],
    supervision_ratio: float = 1.0,
    device: torch.device = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """
    Apply random spatial masking to phenotype label maps.

    Spatial masking sets unobserved pixel values to NaN; training code
    should check for NaN and exclude them from loss computation.

    Args:
        phen_labels       : dict with tensors [B, H, W] or [B, T]
        supervision_ratio : fraction of spatial pixels to keep (0 to 1)
        device            : target device

    Returns:
        masked_labels : copy with spatial maps partially zeroed out
    """
    if supervision_ratio >= 1.0:
        return phen_labels  # no masking

    masked = {}
    mask = None  # lazy init

    for key, val in phen_labels.items():
        if val is None:
            masked[key] = None
            continue

        val_dev = val.to(device) if device is not None else val

        if val_dev.dim() == 3:  # [B, H, W] — spatial map
            B, H, W = val_dev.shape
            if mask is None or mask.shape[-2:] != (H, W):
                mask = make_batch_spatial_mask(B, H, W, supervision_ratio, device=val_dev.device)
            masked[key] = val_dev * mask  # zero out unsupervised pixels

        elif val_dev.dim() == 2:  # [B, T] — temporal curve
            # For temporal curves, apply temporal masking instead
            B, T = val_dev.shape
            keep = int(supervision_ratio * T)
            t_mask = torch.zeros(T, device=val_dev.device)
            perm = torch.randperm(T, device=val_dev.device)[:keep]
            t_mask[perm] = 1.0
            masked[key] = val_dev * t_mask.unsqueeze(0)  # [B, T]

        else:
            masked[key] = val_dev

    return masked


class PhenotypeMaskingCollator:
    """
    DataLoader collate function that applies sparse masking on-the-fly.

    Wraps a standard collate_fn and adds a 'phen_mask' tensor to each batch.

    Args:
        supervision_ratio : fraction of supervised pixels (1.0 = full supervision)
        base_collate_fn   : fallback collate function (default: torch.utils.data.dataloader.default_collate)
    """

    def __init__(
        self,
        supervision_ratio: float = 1.0,
        base_collate_fn=None,
    ):
        self.supervision_ratio = supervision_ratio
        if base_collate_fn is None:
            from torch.utils.data.dataloader import default_collate
            self.base_collate_fn = default_collate
        else:
            self.base_collate_fn = base_collate_fn

    def __call__(self, batch):
        collated = self.base_collate_fn(batch)

        if "phen_labels" in collated and collated["phen_labels"] is not None:
            collated["phen_labels"] = mask_phenotype_labels(
                collated["phen_labels"],
                supervision_ratio=self.supervision_ratio,
            )

        return collated
