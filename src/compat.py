"""
Compatibility patches for neuraloperator version mismatches.

Import this module BEFORE importing AP_neuralop_utils to ensure
all required symbols exist in neuralop.losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _patch_neuralop_losses():
    """
    Add missing loss classes to neuralop.losses that are imported by
    AP_neuralop_utils/training/trainer.py but absent in the installed version.
    """
    try:
        import neuralop.losses as nl
        if not hasattr(nl, "HdivLoss"):
            class HdivLoss(nn.Module):
                """Stub — Hdiv loss not needed for AP model training."""
                def forward(self, *args, **kwargs):
                    return torch.tensor(0.0)
            nl.HdivLoss = HdivLoss

        if not hasattr(nl, "MSELoss"):
            class MSELoss(nn.Module):
                def forward(self, pred, target=None, **kwargs):
                    if target is None:
                        return torch.tensor(0.0)
                    return F.mse_loss(pred, target)
            nl.MSELoss = MSELoss

        # Also patch the module-level __init__ if needed
        import neuralop.losses as _nl_mod
        import sys
        # Re-export via the module so `from neuralop.losses import HdivLoss` works
        sys.modules["neuralop.losses"].HdivLoss = nl.HdivLoss
        sys.modules["neuralop.losses"].MSELoss = getattr(nl, "MSELoss", nl.HdivLoss)

    except ImportError:
        pass  # neuralop not installed


_patch_neuralop_losses()
