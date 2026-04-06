"""
Phenotype-level loss functions for PhenoPINO.

All losses are differentiable w.r.t. the predicted voltage V_hat,
computed by calling the soft phenotype extractors in src/phenotypes.py.

Usage
-----
loss_fn = PhenotypeLoss(alpha_act=1.0, alpha_rep=1.0, alpha_cv=0.2, alpha_dyn=0.5)
losses  = loss_fn(V_hat, phen_labels)
L_phen  = losses['loss_phen']
"""

import torch
import torch.nn as nn

from .phenotypes import (
    soft_activation_time,
    soft_repolarization_time,
    conduction_velocity_map,
    conduction_structure_tv,
    wavefront_area_curve,
)


class PhenotypeLoss(nn.Module):
    """
    Weighted sum of phenotype-level supervision terms.

    Loss terms (all MAE unless noted):
      L_act  — activation-time map
      L_rep  — repolarization-time map
      L_cv   — conduction velocity map (supervised) or TV (unsupervised)
      L_dyn  — wavefront area curve (MSE)
    """

    def __init__(
        self,
        alpha_act: float = 1.0,
        alpha_rep: float = 1.0,
        alpha_cv: float = 0.2,
        alpha_dyn: float = 0.5,
        beta_act: float = 20.0,
        beta_rep: float = 20.0,
        eps_cv: float = 1e-4,
        wavefront_threshold: float = 0.1,
    ):
        super().__init__()
        self.alpha_act = alpha_act
        self.alpha_rep = alpha_rep
        self.alpha_cv = alpha_cv
        self.alpha_dyn = alpha_dyn
        self.beta_act = beta_act
        self.beta_rep = beta_rep
        self.eps_cv = eps_cv
        self.wavefront_threshold = wavefront_threshold

    def forward(
        self,
        V_hat: torch.Tensor,
        phen_labels: dict,
        mask: torch.Tensor = None,
    ) -> dict:
        """
        Compute all phenotype losses.

        Args:
            V_hat       : [B, T, H, W]  predicted voltage (channel 0 of y_pred)
            phen_labels : dict with optional keys
                            'act_map'       [B, H, W]
                            'rep_map'       [B, H, W]
                            'cv_map'        [B, H, W]  (optional)
                            'wavefront_area'[B, T]
            mask        : [B, H, W] optional binary spatial mask for sparse
                          supervision (1 = supervised, 0 = masked out)

        Returns:
            losses : dict with individual scalar losses + 'loss_phen' total
        """
        losses = {}

        # --- Activation time loss ---
        T_act_hat = soft_activation_time(V_hat, beta=self.beta_act)  # [B, H, W]

        act_star = phen_labels.get("act_map")
        if act_star is not None:
            act_star = act_star.to(V_hat.device)
            valid_act = torch.isfinite(act_star)
            if valid_act.any():
                diff_act = torch.abs(T_act_hat - act_star)
                diff_act = torch.where(valid_act, diff_act, torch.zeros_like(diff_act))
                if mask is not None:
                    diff_act = diff_act * mask.to(V_hat.device)
                n_valid = valid_act.float().sum().clamp(min=1.0)
                losses["loss_act"] = diff_act.sum() / n_valid
            else:
                losses["loss_act"] = torch.tensor(0.0, device=V_hat.device)

        # --- Repolarization time loss ---
        T_rep_hat = soft_repolarization_time(V_hat, beta=self.beta_rep)  # [B, H, W]

        rep_star = phen_labels.get("rep_map")
        if rep_star is not None:
            rep_star = rep_star.to(V_hat.device)
            # Mask out NaN labels (cells that didn't repolarize in the window)
            valid_rep = torch.isfinite(rep_star)
            if valid_rep.any():
                diff_rep = torch.abs(T_rep_hat - rep_star)
                diff_rep = torch.where(valid_rep, diff_rep, torch.zeros_like(diff_rep))
                if mask is not None:
                    diff_rep = diff_rep * mask.to(V_hat.device)
                n_valid = valid_rep.float().sum().clamp(min=1.0)
                losses["loss_rep"] = diff_rep.sum() / n_valid
            else:
                losses["loss_rep"] = torch.tensor(0.0, device=V_hat.device)

        # --- Conduction velocity loss ---
        cv_star = phen_labels.get("cv_map")
        if cv_star is not None:
            cv_star = cv_star.to(V_hat.device)
            valid_cv = torch.isfinite(cv_star)
            if valid_cv.any():
                CV_hat = conduction_velocity_map(T_act_hat, eps=self.eps_cv)
                diff_cv = torch.abs(CV_hat - cv_star)
                diff_cv = torch.where(valid_cv, diff_cv, torch.zeros_like(diff_cv))
                losses["loss_cv"] = diff_cv.sum() / valid_cv.float().sum().clamp(min=1.0)
            else:
                # Fall back to TV regularization when no valid CV labels
                losses["loss_cv"] = conduction_structure_tv(T_act_hat, eps=self.eps_cv)
        else:
            # Weakly supervised: penalise spatial discontinuities in CV
            losses["loss_cv"] = conduction_structure_tv(T_act_hat, eps=self.eps_cv)

        # --- Wavefront area dynamics loss ---
        area_star = phen_labels.get("wavefront_area")
        if area_star is not None:
            area_star = area_star.to(V_hat.device)
            valid_area = torch.isfinite(area_star)
            if valid_area.any():
                area_hat = wavefront_area_curve(
                    V_hat, threshold=self.wavefront_threshold
                )  # [B, T]
                diff_area = (area_hat - area_star) ** 2
                diff_area = torch.where(valid_area, diff_area, torch.zeros_like(diff_area))
                losses["loss_dyn"] = diff_area.sum() / valid_area.float().sum().clamp(min=1.0)
            else:
                losses["loss_dyn"] = torch.tensor(0.0, device=V_hat.device)

        # --- Weighted total ---
        components = []
        if "loss_act" in losses:
            components.append(self.alpha_act * losses["loss_act"])
        if "loss_rep" in losses:
            components.append(self.alpha_rep * losses["loss_rep"])
        if "loss_cv" in losses:
            components.append(self.alpha_cv * losses["loss_cv"])
        if "loss_dyn" in losses:
            components.append(self.alpha_dyn * losses["loss_dyn"])

        if components:
            L_phen = torch.stack(components).sum()
        else:
            L_phen = torch.tensor(0.0, device=V_hat.device)

        losses["loss_phen"] = L_phen
        return losses


# ---------------------------------------------------------------------------
# Curriculum warm-up scheduler
# ---------------------------------------------------------------------------

class PhenotypeWeightScheduler:
    """
    Linearly ramps lambda_phen from 0 to lambda_max over warmup_epochs.

    Usage:
        scheduler = PhenotypeWeightScheduler(lambda_max=0.1, warmup_epochs=100)
        lambda_phen = scheduler.get(epoch)
    """

    def __init__(self, lambda_max: float = 0.1, warmup_epochs: int = 100):
        self.lambda_max = lambda_max
        self.warmup_epochs = warmup_epochs

    def get(self, epoch: int) -> float:
        return self.lambda_max * min(1.0, epoch / max(1, self.warmup_epochs))
