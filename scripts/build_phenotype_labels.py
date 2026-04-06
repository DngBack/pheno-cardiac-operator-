"""
Build offline phenotype label tensors from ground-truth trajectories.

For each scenario, load the full GT voltage trajectory (shape [2, T, H, W])
and compute:
  - activation_map   : [H, W]  activation time (ms)
  - rep_map          : [H, W]  repolarization time (ms)
  - apd_map          : [H, W]  APD = rep - act (ms)
  - cv_map           : [H, W]  conduction velocity (cm/ms)
  - wavefront_area   : [T]     fraction of excited domain at each frame

Labels are saved as torch tensors in data/processed/phenotype_labels/{scenario}/.

Usage
-----
python scripts/build_phenotype_labels.py \
    --data_dir CardiacEP-PINOS/Data/Example_datasets \
    --scenarios planar centrifugal stable chaotic \
    --out_dir data/processed/phenotype_labels \
    --t_res 5.0 \
    --grid 101
"""

import argparse
import os
import sys
import numpy as np
import torch
from pathlib import Path

# Allow importing from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval.metrics_phenotype import (
    hard_activation_time,
    hard_repolarization_time,
    hard_apd,
    hard_cv_map,
    hard_wavefront_area_curve,
)


# ---------------------------------------------------------------------------
# Label computation
# ---------------------------------------------------------------------------

def compute_labels_from_trajectory(
    V: np.ndarray,
    t_res: float = 5.0,
    dx_cm: float = 0.1,
    threshold: float = 0.1,
    store_in_frames: bool = False,
) -> dict:
    """
    Compute all phenotype labels from a single voltage trajectory.

    Args:
        V               : [T, H, W]  voltage channel
        t_res           : ms per frame
        dx_cm           : cm per grid cell
        threshold       : wavefront threshold
        store_in_frames : if True, store act/rep in frame units (not ms)
                          Use True for per-window training labels so they
                          match the soft extractor output (also in frame units).

    Returns:
        labels : dict with numpy arrays
    """
    # Activation map
    dVdt = np.diff(V, axis=0)  # [T-1, H, W]
    t_act_idx = np.argmax(dVdt, axis=0)  # [H, W] — frame index of max upstroke
    # Apply threshold: if max dV/dt is very small, the cell didn't activate
    max_dVdt = np.max(dVdt, axis=0)
    not_activated = max_dVdt < 0.01
    t_act_idx_float = t_act_idx.astype(np.float32)
    t_act_idx_float[not_activated] = np.nan

    if store_in_frames:
        T_act = t_act_idx_float  # frame units
    else:
        T_act = t_act_idx_float * t_res  # ms

    # Repolarization map
    t_res_for_rep = 1.0 if store_in_frames else t_res
    T_rep = hard_repolarization_time(V, t_act_idx, threshold=threshold,
                                     t_res=t_res_for_rep)  # ms or frames

    # APD
    APD = hard_apd(T_act, T_rep)

    # CV map (uses spatial gradient of T_act — dx_cm normalises correctly)
    CV = hard_cv_map(T_act if not store_in_frames else T_act * t_res, dx_cm=dx_cm)

    # Wavefront area curve
    area = hard_wavefront_area_curve(V, threshold=threshold)  # [T]

    return {
        "act_map": T_act,
        "rep_map": T_rep,
        "apd_map": APD,
        "cv_map": CV,
        "wavefront_area": area,
        "t_act_idx": t_act_idx,
    }


def compute_labels_batch(
    V_batch: np.ndarray,
    t_res: float = 5.0,
    dx_cm: float = 0.1,
    threshold: float = 0.1,
    store_in_frames: bool = False,
) -> dict:
    """
    Compute phenotype labels over a batch of trajectories.

    Args:
        V_batch : [N, T, H, W]  batch of voltage trajectories

    Returns:
        labels : dict with tensors [N, H, W] or [N, T]
    """
    N = V_batch.shape[0]
    results = {
        "act_map": [],
        "rep_map": [],
        "apd_map": [],
        "cv_map": [],
        "wavefront_area": [],
    }

    for i in range(N):
        lbls = compute_labels_from_trajectory(V_batch[i], t_res=t_res, dx_cm=dx_cm,
                                              threshold=threshold, store_in_frames=store_in_frames)
        results["act_map"].append(lbls["act_map"])
        results["rep_map"].append(lbls["rep_map"])
        results["apd_map"].append(lbls["apd_map"])
        results["cv_map"].append(lbls["cv_map"])
        results["wavefront_area"].append(lbls["wavefront_area"])

        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{N} samples")

    return {k: torch.tensor(np.stack(v), dtype=torch.float32) for k, v in results.items()}


# ---------------------------------------------------------------------------
# File discovery helpers
# ---------------------------------------------------------------------------

def find_full_trajectories(data_dir: str, scenario: str, grid: int) -> list:
    """
    Find full evaluation trajectory .pt files for a given scenario.
    Looks for 2D_AP_eval_full_{grid}_{cm}.pt files.
    """
    scenario_dir = Path(data_dir) / scenario
    found = []
    for subdir in scenario_dir.rglob("2D_AP_eval_full_*.pt"):
        if f"_{grid}_" in subdir.name:
            found.append(subdir)
    return found


def find_train_test_tensors(data_dir: str, scenario: str, grid: int) -> list:
    """
    Find train/test tensor files (2D_AP_train/test_{grid}_{cm}.pt).
    Returns list of (path, split_type) tuples.
    """
    scenario_dir = Path(data_dir) / scenario
    found = []
    for split in ["train", "test"]:
        for f in scenario_dir.rglob(f"2D_AP_{split}_{grid}_*.pt"):
            found.append((f, split))
    return found


# ---------------------------------------------------------------------------
# Main processing logic
# ---------------------------------------------------------------------------

def process_scenario(
    scenario: str,
    data_dir: str,
    out_dir: str,
    grid: int,
    t_res: float,
    threshold: float,
) -> None:
    """
    Build phenotype labels for a single scenario and save to disk.
    """
    dx_cm = 10.0 / (grid - 1)
    out_path = Path(out_dir) / scenario
    out_path.mkdir(parents=True, exist_ok=True)

    data_dir_p = Path(data_dir)

    # Strategy 1: full evaluation trajectory → per-trajectory labels
    full_files = find_full_trajectories(str(data_dir_p), scenario, grid)
    for traj_path in full_files:
        print(f"\nProcessing full trajectory: {traj_path}")
        traj = torch.load(traj_path, map_location="cpu")  # (2, T, H, W)

        if traj.dim() == 4 and traj.shape[0] == 2:
            V = traj[0].numpy()  # [T, H, W]
        else:
            raise ValueError(f"Unexpected tensor shape: {traj.shape}")

        labels = compute_labels_from_trajectory(V, t_res=t_res, dx_cm=dx_cm, threshold=threshold)

        # Convert to float32 tensors
        label_tensors = {k: torch.tensor(v, dtype=torch.float32)
                         for k, v in labels.items()}

        cm = traj_path.stem.split("_")[-1]  # conductivity multiplier from filename
        save_name = f"phenotype_labels_full_{grid}_{cm}.pt"
        save_path = out_path / save_name
        torch.save(label_tensors, save_path)
        print(f"  Saved {save_path}")
        print(f"  act_map: mean={labels['act_map'].mean():.1f}ms  std={labels['act_map'].std():.1f}ms")

    # Strategy 2: train/test tensors → batch phenotype labels
    train_test_files = find_train_test_tensors(str(data_dir_p), scenario, grid)
    for traj_path, split in train_test_files:
        print(f"\nProcessing {split} tensor: {traj_path}")
        data = torch.load(traj_path, map_location="cpu")  # dict with 'x' and 'y'
        if isinstance(data, dict):
            # Shape: [N, 2, T_window, H, W]
            y_tensor = data["y"].float()  # use output windows
        else:
            print(f"  Unexpected format: {type(data)}, skipping")
            continue

        N, C, T_w, H, W = y_tensor.shape
        V_batch = y_tensor[:, 0].numpy()  # [N, T_window, H, W]

        print(f"  Building labels for {N} windows of shape [{T_w}, {H}, {W}]")
        if N == 0:
            print("  Skipping — no samples found")
            continue
        # Use frame units for training labels (to match soft extractor output)
        labels_batch = compute_labels_batch(V_batch, t_res=t_res, dx_cm=dx_cm,
                                            threshold=threshold, store_in_frames=True)
        # Remove CV map from per-window labels (use TV regularization instead)
        labels_batch.pop("cv_map", None)
        labels_batch.pop("apd_map", None)  # APD derived from act+rep, not needed separately

        cm_str = traj_path.stem.split("_")[-1]  # conductivity from filename
        save_name = f"phenotype_labels_{split}_{grid}_{cm_str}.pt"
        save_path = out_path / save_name
        torch.save(labels_batch, save_path)
        print(f"  Saved {save_path}  act_map shape={labels_batch['act_map'].shape}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build phenotype labels from GT trajectories")
    parser.add_argument("--data_dir", type=str,
                        default="CardiacEP-PINOS/Data/Example_datasets",
                        help="Root directory for scenario datasets")
    parser.add_argument("--scenarios", nargs="+",
                        default=["planar", "centrifugal", "stable", "chaotic"],
                        help="Scenarios to process")
    parser.add_argument("--out_dir", type=str,
                        default="data/processed/phenotype_labels",
                        help="Output directory for label files")
    parser.add_argument("--grid", type=int, default=101,
                        help="Spatial grid resolution")
    parser.add_argument("--t_res", type=float, default=5.0,
                        help="Time resolution in ms per frame")
    parser.add_argument("--threshold", type=float, default=0.1,
                        help="Voltage threshold for wavefront / repolarization")
    args = parser.parse_args()

    print(f"Building phenotype labels from {args.data_dir}")
    print(f"Scenarios: {args.scenarios}")

    for scenario in args.scenarios:
        print(f"\n{'=' * 60}")
        print(f"Scenario: {scenario}")
        print(f"{'=' * 60}")
        process_scenario(
            scenario=scenario,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            grid=args.grid,
            t_res=args.t_res,
            threshold=args.threshold,
        )

    print("\nDone. Phenotype labels saved to:", args.out_dir)


if __name__ == "__main__":
    main()
