"""
Resolve checkpoint run directories and training-time P2P proxies.

FNO/PINO use PINO_Train result folders: {model}_{scenario}_* under checkpoints/.
PhenoPINO uses: checkpoints/phenopino/{scenario}_full_*.

When multiple runs exist, the directory with the latest mtime is chosen.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def resolve_checkpoint_run_dir(ckpt_root: str | Path, model_type: str, scenario: str) -> Path | None:
    """
    Return the latest checkpoint run directory for (model_type, scenario), or None.

    model_type: fno | pino | phenopino
    """
    base = Path(ckpt_root)
    if model_type == "phenopino":
        sub = base / "phenopino"
        if not sub.is_dir():
            return None
        pattern = f"{scenario}_full_*"
        candidates = [d for d in sub.glob(pattern) if d.is_dir()]
    else:
        pattern = f"{model_type}_{scenario}_*"
        candidates = [d for d in base.glob(pattern) if d.is_dir()]

    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def p2p_rmse_from_training_log(training_log_path: Path) -> float | None:
    """
    Best validation RMSE from PINO_Train training_log.json (min over epochs that log *_rmse).
    """
    try:
        with open(training_log_path) as f:
            log = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(log, list):
        return None
    best: float | None = None
    rmse_key = re.compile(r"_rmse$")
    for entry in log:
        if not isinstance(entry, dict):
            continue
        for k, v in entry.items():
            if rmse_key.search(k) and isinstance(v, (int, float)):
                if best is None or float(v) < best:
                    best = float(v)
    return best


def p2p_rmse_from_phenopino_metrics(metrics_path: Path) -> float | None:
    """
    Median val_loss from training_metrics.json (robust proxy when no P2P eval JSON).
    Validation can spike on hard scenarios; median tracks the typical epoch better than min.
    """
    try:
        with open(metrics_path) as f:
            log = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(log, list):
        return None
    vals: list[float] = []
    for entry in log:
        if not isinstance(entry, dict):
            continue
        v = entry.get("val_loss")
        if isinstance(v, (int, float)) and np.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return None
    med = float(np.median(np.asarray(vals, dtype=np.float64)))
    # If validation is numerically unstable, omit proxy (user should run eval_phenopino.py)
    if med > 1e4:
        return None
    return med


def load_best_model_results_p2p(json_path: Path) -> float | None:
    """Parse Best_Model_Results.json from CardiacEP Evaluation_* (channel-wise RMSE)."""
    try:
        with open(json_path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    for ch_key, ch_data in data.items():
        if not isinstance(ch_data, dict):
            continue
        if "0" in str(ch_key) or "Voltage" in str(ch_key):
            for key in ("Overall RMSE:", "Overall RMSE", "rmse", "RMSE"):
                if key in ch_data and isinstance(ch_data[key], (int, float)):
                    return float(ch_data[key])
    return None
