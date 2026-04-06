"""
Hard (non-differentiable) phenotype metrics for evaluation.

These are used ONLY at evaluation time (not during training).
They operate on numpy arrays or torch tensors and return scalar metrics.
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional


# ---------------------------------------------------------------------------
# Hard offline extractors (from ground-truth or predicted trajectories)
# ---------------------------------------------------------------------------

def hard_activation_time(V: np.ndarray, t_res: float = 1.0) -> np.ndarray:
    """
    Compute hard activation time map from a voltage trajectory.

    Activation = time of maximum upstroke (argmax dV/dt).

    Args:
        V      : [T, H, W]  voltage array (numpy)
        t_res  : time resolution in ms per frame (for scaling output to ms)

    Returns:
        T_act  : [H, W]  activation time in ms
    """
    dVdt = np.diff(V, axis=0)                         # [T-1, H, W]
    t_act_idx = np.argmax(dVdt, axis=0)               # [H, W]  frame index
    return t_act_idx.astype(np.float32) * t_res


def hard_repolarization_time(
    V: np.ndarray,
    t_act_idx: np.ndarray,
    threshold: float = 0.1,
    t_res: float = 1.0,
) -> np.ndarray:
    """
    Compute hard repolarization time map.

    Repolarization = first time V < threshold after activation.

    Args:
        V          : [T, H, W]
        t_act_idx  : [H, W]  activation frame indices (integer)
        threshold  : voltage threshold
        t_res      : ms per frame

    Returns:
        T_rep : [H, W]  repolarization time in ms (nan where not found)
    """
    T, H, W = V.shape
    T_rep = np.full((H, W), np.nan, dtype=np.float32)

    for i in range(H):
        for j in range(W):
            ta = int(t_act_idx[i, j])
            after_act = V[ta:, i, j]
            below = np.where(after_act < threshold)[0]
            if len(below) > 0:
                T_rep[i, j] = (ta + below[0]) * t_res

    return T_rep


def hard_apd(T_act: np.ndarray, T_rep: np.ndarray) -> np.ndarray:
    """APD = T_rep - T_act (both in ms). [H, W]"""
    return T_rep - T_act


def hard_cv_map(T_act_ms: np.ndarray, dx_cm: float = 0.1, eps: float = 1e-4) -> np.ndarray:
    """
    Conduction velocity map: CV(x) = 1 / (||grad T_act|| + eps).

    Args:
        T_act_ms : [H, W] activation time in ms
        dx_cm    : spatial resolution in cm
        eps      : numerical stability

    Returns:
        CV : [H, W]  in cm/ms
    """
    # Use numpy gradient for central differences
    dTdy, dTdx = np.gradient(T_act_ms, dx_cm)  # returns (grad_row, grad_col)
    grad_norm = np.sqrt(dTdx ** 2 + dTdy ** 2 + eps ** 2)
    return 1.0 / grad_norm


def hard_wavefront_area_curve(V: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """
    Wavefront area fraction at each timestep.

    Args:
        V         : [T, H, W]
        threshold : voltage threshold

    Returns:
        area : [T]  fraction of pixels above threshold
    """
    H, W = V.shape[1], V.shape[2]
    return (V > threshold).sum(axis=(1, 2)) / (H * W)


# ---------------------------------------------------------------------------
# Evaluation metrics (comparing predicted vs GT phenotypes)
# ---------------------------------------------------------------------------

def activation_mae(
    T_act_pred: np.ndarray,
    T_act_gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Mean absolute error of activation time maps (in frame units or ms)."""
    diff = np.abs(T_act_pred - T_act_gt)
    if valid_mask is not None:
        diff = diff[valid_mask]
    return float(np.nanmean(diff))


def repolarization_mae(
    T_rep_pred: np.ndarray,
    T_rep_gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Mean absolute error of repolarization time maps."""
    diff = np.abs(T_rep_pred - T_rep_gt)
    if valid_mask is not None:
        diff = diff[valid_mask]
    return float(np.nanmean(diff))


def apd_mae(
    apd_pred: np.ndarray,
    apd_gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Mean absolute error of APD maps."""
    diff = np.abs(apd_pred - apd_gt)
    if valid_mask is not None:
        diff = diff[valid_mask]
    return float(np.nanmean(diff))


def wavefront_dyn_error(
    area_pred: np.ndarray,
    area_gt: np.ndarray,
) -> float:
    """MSE between wavefront area curves."""
    return float(np.mean((area_pred - area_gt) ** 2))


# ---------------------------------------------------------------------------
# All-in-one evaluation helper
# ---------------------------------------------------------------------------

def compute_all_phenotype_metrics(
    V_pred: np.ndarray,
    V_gt: np.ndarray,
    t_res: float = 5.0,
    dx_cm: float = 0.1,
    threshold: float = 0.1,
) -> Dict[str, float]:
    """
    Compute all phenotype metrics given predicted and GT voltage trajectories.

    Args:
        V_pred  : [T, H, W]  predicted voltage (channel 0)
        V_gt    : [T, H, W]  ground truth voltage
        t_res   : ms per frame
        dx_cm   : cm per grid cell
        threshold : wavefront threshold

    Returns:
        metrics : dict with keys act_mae, rep_mae, apd_mae, wavefront_dyn_err
    """
    T, H, W = V_gt.shape

    # Ground-truth phenotypes
    T_act_gt = hard_activation_time(V_gt, t_res=t_res)
    t_act_idx_gt = np.argmax(np.diff(V_gt, axis=0), axis=0)
    T_rep_gt = hard_repolarization_time(V_gt, t_act_idx_gt, threshold=threshold, t_res=t_res)
    apd_gt = hard_apd(T_act_gt, T_rep_gt)
    area_gt = hard_wavefront_area_curve(V_gt, threshold=threshold)

    # Predicted phenotypes
    T_act_pred = hard_activation_time(V_pred, t_res=t_res)
    t_act_idx_pred = np.argmax(np.diff(V_pred, axis=0), axis=0)
    T_rep_pred = hard_repolarization_time(V_pred, t_act_idx_pred, threshold=threshold, t_res=t_res)
    apd_pred = hard_apd(T_act_pred, T_rep_pred)
    area_pred = hard_wavefront_area_curve(V_pred, threshold=threshold)

    # Valid mask (both GT and pred have finite values)
    valid = np.isfinite(T_act_gt) & np.isfinite(T_act_pred)

    metrics = {
        "act_mae": activation_mae(T_act_pred, T_act_gt, valid),
        "rep_mae": repolarization_mae(T_rep_pred, T_rep_gt, valid & np.isfinite(T_rep_gt) & np.isfinite(T_rep_pred)),
        "apd_mae": apd_mae(apd_pred, apd_gt, valid & np.isfinite(apd_gt) & np.isfinite(apd_pred)),
        "wavefront_dyn_err": wavefront_dyn_error(area_pred, area_gt),
    }
    return metrics


def compute_field_metrics(
    V_pred: np.ndarray,
    V_gt: np.ndarray,
) -> Dict[str, float]:
    """
    Standard field-level metrics: P2P RMSE and mean MAE.

    Args:
        V_pred : [T, H, W]
        V_gt   : [T, H, W]

    Returns:
        metrics dict with 'rmse', 'mae'
    """
    diff = V_pred - V_gt
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    return {"rmse": rmse, "mae": mae}
