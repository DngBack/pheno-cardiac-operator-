"""
Evaluate a trained PhenoPINO (or FNO/PINO baseline) checkpoint.

Runs autoregressive rollout on the full evaluation trajectory and outputs:
  - Field metrics : P2P RMSE, Rollout RMSE, MAE
  - Phenotype metrics : act_mae, rep_mae, apd_mae, wavefront_dyn_err
  - Per-timestep error accumulation curves (for Figure 4)

Saves results to JSON in the same folder as the checkpoint.

Usage
-----
python scripts/eval_phenopino.py \
    --ckpt        outputs/checkpoints/phenopino_planar_full/best_model_state_dict.pt \
    --eval_path   CardiacEP-PINOS/Data/Example_datasets/planar/Full_Set_200_frames_5_inputsteps_5_outputsteps \
    --config      configs/phenopino_default.yaml \
    --eval_res    101 \
    --conmul      1.0 \
    --horizon     200
"""

import sys
import os
import argparse
import json
import re
import numpy as np
import torch
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
CARDIACEP = WORKSPACE / "CardiacEP-PINOS"
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(CARDIACEP))

import yaml
from src.compat import _patch_neuralop_losses  # noqa: F401
from neuralop.models import FNO
from neuralop.layers.embeddings import GridEmbeddingND

from src.eval.rollout_phenotype import evaluate_model_rollout, evaluate_error_accumulation


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def parse_dataset_info(info_path: str) -> dict:
    info = {}
    with open(info_path) as f:
        for line in f:
            if line.startswith("Timestep resolution"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["delta_t"] = int(nums[0])
            elif line.startswith("Input-Output pairs"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["time_frames"] = int(nums[0])
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       required=True,  help="Path to model state_dict .pt")
    parser.add_argument("--eval_path",  required=True,  help="Path to Full_Set evaluation folder")
    parser.add_argument("--config",     default="configs/phenopino_default.yaml")
    parser.add_argument("--eval_res",   type=int, default=101)
    parser.add_argument("--conmul",     type=float, default=1.0)
    parser.add_argument("--horizon",    type=int, default=200)
    parser.add_argument("--device",     default="cuda")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    cfg = load_config(WORKSPACE / args.config)

    # Dataset info
    info_path = os.path.join(args.eval_path, f"dataset_info_{args.eval_res}_{args.conmul}.txt")
    info = parse_dataset_info(info_path)
    delta_t = info.get("delta_t", 5)
    time_frames = info.get("time_frames", cfg["data"]["frames"])
    time_boundary = float(delta_t) * (time_frames - 1)

    # Load full GT trajectory
    full_tensor_path = os.path.join(
        args.eval_path, f"2D_AP_eval_full_{args.eval_res}_{args.conmul}.pt"
    )
    if not os.path.exists(full_tensor_path):
        print(f"[error] GT trajectory not found: {full_tensor_path}")
        print("        Generate it with data_constructor_openCARP.py --tr 0.0")
        sys.exit(1)

    y_true = torch.load(full_tensor_path, map_location="cpu")  # [2, T, H, W]
    print(f"GT trajectory: {y_true.shape}")

    # Build model
    embedding = GridEmbeddingND(
        in_channels=cfg["model"]["in_channels"],
        dim=3,
        grid_boundaries=[
            [0, float(time_boundary)],
            [0, cfg["model"]["mesh_size_cm"]],
            [0, cfg["model"]["mesh_size_cm"]],
        ],
    )
    model = FNO(
        n_modes=tuple(cfg["model"]["n_modes"]),
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        hidden_channels=cfg["model"]["hidden_channels"],
        projection_channel_ratio=cfg["model"]["projection_channel_ratio"],
        positional_embedding=embedding,
    ).to(device)

    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt}")

    # --- Full rollout evaluation ---
    metrics = evaluate_model_rollout(
        model=model,
        y_true_full=y_true,
        window_size=time_frames,
        t_res=float(delta_t),
        dx_cm=10.0 / (args.eval_res - 1),
        wavefront_threshold=cfg["data"]["wavefront_threshold"],
        device=device,
        horizon=args.horizon,
    )

    print("\n=== Rollout Metrics ===")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v:.4f}")

    # Save metrics
    ckpt_dir = Path(args.ckpt).parent
    metrics_path = ckpt_dir / "rollout_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # --- Per-timestep error accumulation (for Figure 4) ---
    print("\nComputing per-timestep error accumulation...")
    curves = evaluate_error_accumulation(
        model=model,
        y_true_full=y_true,
        window_size=time_frames,
        t_res=float(delta_t),
        wavefront_threshold=cfg["data"]["wavefront_threshold"],
        device=device,
    )
    curves_serializable = {k: v.tolist() for k, v in curves.items()}
    curves_path = ckpt_dir / "error_accumulation.json"
    with open(curves_path, "w") as f:
        json.dump(curves_serializable, f, indent=2)
    print(f"Error accumulation saved to: {curves_path}")


if __name__ == "__main__":
    main()
