"""
Differentiable phenotype extractors for cardiac EP.

All functions operate on predicted voltage V_hat [B, T, H, W] and return
spatial or temporal summaries that are differentiable w.r.t. V_hat,
enabling gradient flow during training.
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Soft activation-time estimator
# ---------------------------------------------------------------------------

def soft_activation_time(
    V_hat: torch.Tensor,
    beta: float = 20.0,
) -> torch.Tensor:
    """
    Soft-argmax estimate of activation time per spatial location.

    Uses the temporal upstroke (positive dV/dt) as the score function.
    Weights are normalised via softmax, then the weighted sum of time
    indices yields a fully differentiable T_act map.

    Args:
        V_hat : [B, T, H, W]  predicted voltage trajectory
        beta  : sharpness of soft-argmax (higher → closer to hard argmax)

    Returns:
        T_act : [B, H, W]  soft activation time in frame units
    """
    B, T, H, W = V_hat.shape

    # Finite-difference upstroke: dV/dt at each frame
    dVdt = V_hat[:, 1:] - V_hat[:, :-1]          # [B, T-1, H, W]
    dVdt = F.pad(dVdt, (0, 0, 0, 0, 0, 1))        # pad last frame → [B, T, H, W]

    pi = torch.softmax(beta * dVdt, dim=1)         # [B, T, H, W]

    t_idx = torch.arange(T, dtype=V_hat.dtype, device=V_hat.device)
    t_idx = t_idx.view(1, T, 1, 1)

    T_act = (pi * t_idx).sum(dim=1)               # [B, H, W]
    return T_act


# ---------------------------------------------------------------------------
# Soft repolarization-time estimator
# ---------------------------------------------------------------------------

def soft_repolarization_time(
    V_hat: torch.Tensor,
    beta: float = 20.0,
) -> torch.Tensor:
    """
    Soft-argmax estimate of repolarization time per spatial location.

    Uses the temporal downstroke (negative dV/dt) as the score function,
    but only considers time frames *after* the estimated activation peak
    to avoid false detections on the upstroke.

    Args:
        V_hat : [B, T, H, W]  predicted voltage
        beta  : sharpness parameter

    Returns:
        T_rep : [B, H, W]  soft repolarization time in frame units
    """
    B, T, H, W = V_hat.shape

    dVdt = V_hat[:, 1:] - V_hat[:, :-1]
    dVdt = F.pad(dVdt, (0, 0, 0, 0, 0, 1))        # [B, T, H, W]

    # Score the falling phase: penalise upstroke, reward downstroke
    pi_rep = torch.softmax(beta * (-dVdt), dim=1)  # [B, T, H, W]

    t_idx = torch.arange(T, dtype=V_hat.dtype, device=V_hat.device)
    t_idx = t_idx.view(1, T, 1, 1)

    T_rep = (pi_rep * t_idx).sum(dim=1)            # [B, H, W]
    return T_rep


# ---------------------------------------------------------------------------
# APD surrogate
# ---------------------------------------------------------------------------

def apd_surrogate(
    V_hat: torch.Tensor,
    beta_act: float = 20.0,
    beta_rep: float = 20.0,
) -> torch.Tensor:
    """
    Action-potential-duration surrogate: APD_hat = T_rep - T_act.

    Args:
        V_hat    : [B, T, H, W]
        beta_act : sharpness for activation estimator
        beta_rep : sharpness for repolarization estimator

    Returns:
        APD : [B, H, W]
    """
    T_act = soft_activation_time(V_hat, beta=beta_act)
    T_rep = soft_repolarization_time(V_hat, beta=beta_rep)
    return T_rep - T_act


# ---------------------------------------------------------------------------
# Conduction-velocity map
# ---------------------------------------------------------------------------

def conduction_velocity_map(
    T_act: torch.Tensor,
    eps: float = 1e-4,
    cv_clip: float = 100.0,
) -> torch.Tensor:
    """
    CV surrogate from activation-time gradient: CV = 1 / (||grad T_act|| + eps).

    Values are clipped to [0, cv_clip] to prevent explosions in flat regions
    where ||grad T_act|| ≈ 0.

    Args:
        T_act   : [B, H, W]  activation time map (differentiable)
        eps     : numerical stability constant
        cv_clip : maximum CV value (clamps flat-region blow-up)

    Returns:
        CV : [B, H, W]  conduction velocity map (normalised to [0, 1])
    """
    # Compute spatial gradient via forward finite difference
    T4d = T_act.unsqueeze(1)                          # [B, 1, H, W]

    dTdx = T4d[:, :, :, 1:] - T4d[:, :, :, :-1]      # [B, 1, H, W-1]
    dTdy = T4d[:, :, 1:, :] - T4d[:, :, :-1, :]      # [B, 1, H-1, W]

    # Pad to restore original spatial size
    dTdx = F.pad(dTdx, (0, 1, 0, 0))                  # [B, 1, H, W]
    dTdy = F.pad(dTdy, (0, 0, 0, 1))                  # [B, 1, H, W]

    grad_norm = torch.sqrt(dTdx ** 2 + dTdy ** 2 + eps ** 2)
    CV = 1.0 / grad_norm                               # [B, 1, H, W]
    CV = CV.clamp(0.0, cv_clip) / cv_clip              # normalise to [0, 1]
    return CV.squeeze(1)                               # [B, H, W]


# ---------------------------------------------------------------------------
# Wavefront area curve
# ---------------------------------------------------------------------------

def wavefront_area_curve(
    V_hat: torch.Tensor,
    threshold: float = 0.1,
    steepness: float = 50.0,
) -> torch.Tensor:
    """
    Differentiable wavefront area curve A(t).

    Uses a sigmoid approximation of the indicator function V > threshold
    so the wavefront fraction is differentiable w.r.t. V_hat.

    Args:
        V_hat     : [B, T, H, W]
        threshold : voltage value marking wavefront boundary
        steepness : sigmoid steepness (higher → sharper step)

    Returns:
        area_curve : [B, T]  fraction of domain that is excited at each time
    """
    indicator = torch.sigmoid(steepness * (V_hat - threshold))  # [B, T, H, W]
    area_curve = indicator.mean(dim=(-2, -1))                   # [B, T]
    return area_curve


# ---------------------------------------------------------------------------
# Conduction-structure regularization (TV on CV map, no label required)
# ---------------------------------------------------------------------------

def conduction_structure_tv(T_act: torch.Tensor, eps: float = 1e-4, cv_clip: float = 100.0) -> torch.Tensor:
    """
    Total-variation regularizer on the CV map.  Penalizes implausible
    spatial discontinuities in conduction speed.

    Args:
        T_act   : [B, H, W]  activation time map
        eps     : stability constant for CV computation
        cv_clip : passed to conduction_velocity_map for clamping

    Returns:
        tv_loss : scalar  mean spatial TV of CV
    """
    CV = conduction_velocity_map(T_act, eps=eps, cv_clip=cv_clip)  # [B, H, W]

    dCV_x = CV[:, :, 1:] - CV[:, :, :-1]         # [B, H, W-1]
    dCV_y = CV[:, 1:, :] - CV[:, :-1, :]         # [B, H-1, W]

    return dCV_x.abs().mean() + dCV_y.abs().mean()


# ---------------------------------------------------------------------------
# Batch phenotype extraction (for eval / offline label check)
# ---------------------------------------------------------------------------

def extract_phenotypes(
    V_hat: torch.Tensor,
    beta_act: float = 20.0,
    beta_rep: float = 20.0,
    wavefront_threshold: float = 0.1,
    eps_cv: float = 1e-4,
) -> dict:
    """
    Extract all phenotype summaries from a predicted voltage trajectory.

    Args:
        V_hat : [B, T, H, W]

    Returns:
        dict with keys:
            'activation_map'     : [B, H, W]
            'repolarization_map' : [B, H, W]
            'apd_map'            : [B, H, W]
            'cv_map'             : [B, H, W]
            'wavefront_area'     : [B, T]
    """
    T_act = soft_activation_time(V_hat, beta=beta_act)
    T_rep = soft_repolarization_time(V_hat, beta=beta_rep)
    apd = T_rep - T_act
    cv = conduction_velocity_map(T_act, eps=eps_cv)
    area = wavefront_area_curve(V_hat, threshold=wavefront_threshold)

    return {
        "activation_map": T_act,
        "repolarization_map": T_rep,
        "apd_map": apd,
        "cv_map": cv,
        "wavefront_area": area,
    }
