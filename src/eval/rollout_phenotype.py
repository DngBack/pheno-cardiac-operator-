"""
Rollout evaluation with phenotype metrics.

Runs the trained model autoregressively over a full trajectory and computes
both field-level (RMSE) and phenotype-level (act_mae, rep_mae, ...) metrics.
"""

import sys
import os
import time
import json
import numpy as np
import torch
from pathlib import Path
from typing import Optional, Dict

from .metrics_phenotype import compute_all_phenotype_metrics, compute_field_metrics


# ---------------------------------------------------------------------------
# Autoregressive rollout (mirrors operator_simulator in Evaluation_Rollout.py)
# ---------------------------------------------------------------------------

def operator_rollout(
    model: torch.nn.Module,
    initial_window: torch.Tensor,
    total_steps: int,
    window_size: int,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Run trained model autoregressively.

    Args:
        model          : trained FNO/PhenoPINO
        initial_window : [1, C, W, H, Sp]  seed context
        total_steps    : number of future frames to predict
        window_size    : prediction window (same as training)
        device         : 'cuda' or 'cpu'

    Returns:
        trajectory : [C, W + total_steps, H, Sp]  full predicted trajectory
    """
    state = initial_window.to(device)
    rollout = [state]

    t0 = time.time()
    steps_done = 0
    with torch.no_grad():
        while steps_done < total_steps:
            y_pred = model(state)

            steps_left = total_steps - steps_done
            if steps_left < window_size:
                y_pred = y_pred[:, :, :steps_left]

            rollout.append(y_pred)
            state = y_pred
            steps_done += y_pred.shape[2]

    elapsed = time.time() - t0
    prediction = torch.cat(rollout, dim=2).squeeze(0)  # [C, T_total, H, W]
    print(f"Rollout completed in {elapsed:.1f}s — shape: {prediction.shape}")
    return prediction


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate_model_rollout(
    model: torch.nn.Module,
    y_true_full: torch.Tensor,
    window_size: int = 5,
    t_res: float = 5.0,
    dx_cm: float = 0.1,
    wavefront_threshold: float = 0.1,
    device: str = "cuda",
    random_start: bool = False,
    horizon: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate a trained model via rollout and compute field + phenotype metrics.

    Args:
        model          : model to evaluate
        y_true_full    : [C, T, H, W]  full GT trajectory tensor
        window_size    : input/output window (e.g. 5)
        t_res          : ms per frame
        dx_cm          : cm per grid cell
        wavefront_threshold
        device         : 'cuda' or 'cpu'
        random_start   : if True, pick a random seed window
        horizon        : max frames to simulate (default: full trajectory)

    Returns:
        metrics : dict with all scalar metrics
    """
    model.eval()
    y_true_full = y_true_full.to(device)
    C, T_full, H, W = y_true_full.shape

    if horizon is None:
        horizon = T_full

    # Seed window
    if random_start:
        start_idx = np.random.randint(0, max(1, T_full - window_size - horizon))
    else:
        start_idx = 0

    x0 = y_true_full[:, start_idx:start_idx + window_size].unsqueeze(0)  # [1, C, W, H, Sp]
    total_steps = min(horizon, T_full - start_idx - window_size)

    y_pred_traj = operator_rollout(model, x0, total_steps, window_size, device)
    # y_pred_traj: [C, W + total_steps, H, W]

    # Align with ground truth
    pred_T = y_pred_traj.shape[1]
    gt_T   = T_full - start_idx
    min_T  = min(pred_T, gt_T)

    V_pred = y_pred_traj[0, :min_T].detach().cpu().numpy()   # [T, H, W]
    V_gt   = y_true_full[0, start_idx:start_idx + min_T].detach().cpu().numpy()

    # Field metrics
    field_metrics = compute_field_metrics(V_pred, V_gt)

    # Phenotype metrics
    phen_metrics = compute_all_phenotype_metrics(
        V_pred, V_gt,
        t_res=t_res,
        dx_cm=dx_cm,
        threshold=wavefront_threshold,
    )

    return {**field_metrics, **phen_metrics}


# ---------------------------------------------------------------------------
# Per-timestep error accumulation (for Figure 4)
# ---------------------------------------------------------------------------

def evaluate_error_accumulation(
    model: torch.nn.Module,
    y_true_full: torch.Tensor,
    window_size: int = 5,
    t_res: float = 5.0,
    wavefront_threshold: float = 0.1,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """
    Compute per-timestep RMSE, act MAE, rep MAE for Figure 4.

    Returns:
        curves : dict mapping metric name → [T] array
    """
    model.eval()
    y_true_full = y_true_full.to(device)
    C, T_full, H, W = y_true_full.shape

    x0 = y_true_full[:, :window_size].unsqueeze(0)
    total_steps = T_full - window_size

    y_pred = operator_rollout(model, x0, total_steps, window_size, device)
    min_T = min(y_pred.shape[1], T_full)

    V_pred = y_pred[0, :min_T].detach().cpu().numpy()
    V_gt   = y_true_full[0, :min_T].detach().cpu().numpy()

    # Per-timestep RMSE
    rmse_per_t = np.sqrt(np.mean((V_pred - V_gt) ** 2, axis=(-2, -1)))  # [T]

    # Per-timestep activation error: compare activation maps computed from
    # truncated trajectories up to time t
    act_err_per_t = np.zeros(min_T)
    rep_err_per_t = np.zeros(min_T)

    for t_end in range(window_size + 1, min_T + 1):
        from .metrics_phenotype import (
            hard_activation_time, hard_repolarization_time,
            hard_apd, activation_mae, repolarization_mae
        )
        V_pred_t = V_pred[:t_end]
        V_gt_t   = V_gt[:t_end]

        T_act_pred = hard_activation_time(V_pred_t, t_res=t_res)
        T_act_gt   = hard_activation_time(V_gt_t, t_res=t_res)
        valid = np.isfinite(T_act_pred) & np.isfinite(T_act_gt)
        act_err_per_t[t_end - 1] = activation_mae(T_act_pred, T_act_gt, valid) if valid.any() else 0.0

        t_idx_pred = np.argmax(np.diff(V_pred_t, axis=0), axis=0)
        t_idx_gt   = np.argmax(np.diff(V_gt_t,   axis=0), axis=0)
        T_rep_pred = hard_repolarization_time(V_pred_t, t_idx_pred, t_res=t_res)
        T_rep_gt   = hard_repolarization_time(V_gt_t,   t_idx_gt,   t_res=t_res)
        rep_valid = valid & np.isfinite(T_rep_pred) & np.isfinite(T_rep_gt)
        rep_err_per_t[t_end - 1] = repolarization_mae(T_rep_pred, T_rep_gt, rep_valid) if rep_valid.any() else 0.0

    return {
        "rmse_per_t": rmse_per_t,
        "act_err_per_t": act_err_per_t,
        "rep_err_per_t": rep_err_per_t,
    }
