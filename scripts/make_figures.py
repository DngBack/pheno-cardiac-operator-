"""
Generate all paper figures for PhenoPINO.

Figure layout:
  Fig 2 — Qualitative rollout comparison (GT vs FNO vs PINO vs Ours)
  Fig 3 — Activation / repolarization maps + error heatmaps
  Fig 4 — Long-horizon error accumulation curves
  Fig 5 — Sparse supervision robustness
  Fig 6 — Resolution transfer
  Fig 7 — Ablation: per-loss contribution (optional)

Usage
-----
python scripts/make_figures.py \
    --results_dir outputs \
    --out_dir     outputs/figures \
    [--scenario   planar]
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))
_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))

from checkpoint_paths import resolve_checkpoint_run_dir


# ─── Style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

MODEL_COLORS = {
    "FNO":       "#4878CF",
    "PINO":      "#6ACC65",
    "PhenoPINO": "#D65F5F",
}
MODEL_LABELS = {
    "fno":       "FNO",
    "pino":      "PINO",
    "phenopino": "PhenoPINO (ours)",
}


# ─── Utility ────────────────────────────────────────────────────────────────

def load_json(path: str) -> dict | list:
    with open(path) as f:
        return json.load(f)


def find_ckpt_dir(results_dir: str, model_type: str, scenario: str) -> str | None:
    base = Path(results_dir) / "checkpoints"
    run = resolve_checkpoint_run_dir(base, model_type, scenario)
    return str(run) if run is not None else None


def load_rollout_trajectory(
    ckpt_dir: str, scenario: str, grid: int = 101, conmul: float = 1.0
) -> np.ndarray | None:
    """Load predicted rollout from a checkpoint directory (if saved)."""
    traj_path = Path(ckpt_dir) / "rollout_voltage.npy"
    if traj_path.exists():
        return np.load(str(traj_path))
    return None


def load_gt_trajectory(
    data_base: str, scenario: str, grid: int = 101, conmul: float = 1.0
) -> np.ndarray | None:
    """Load GT voltage trajectory."""
    full_pt = (
        Path(data_base) / scenario
        / "Full_Set_200_frames_5_inputsteps_5_outputsteps"
        / f"2D_AP_eval_full_{grid}_{conmul}.pt"
    )
    if full_pt.exists():
        traj = torch.load(full_pt, map_location="cpu")
        return traj[0].numpy()  # [T, H, W] — voltage channel
    return None


# ─── Figure 2: Qualitative rollout comparison ───────────────────────────────

def fig2_rollout_comparison(
    scenarios, model_types, data_base, results_dir, out_dir,
    t_frames=(50, 100, 150),
):
    """
    4 rows (scenarios) × 4 columns (GT, FNO, PINO, Ours) at 3 timesteps.
    """
    n_rows = len(scenarios)
    n_models = len(model_types) + 1  # +1 for GT
    n_time = len(t_frames)

    fig_width = 3.5 * n_models * n_time / 3 + 0.5
    fig_height = 2.5 * n_rows
    fig, axes = plt.subplots(
        n_rows, n_models, figsize=(fig_width, fig_height),
        squeeze=False,
    )

    col_labels = ["GT"] + [MODEL_LABELS.get(m, m) for m in model_types]

    for row, scenario in enumerate(scenarios):
        gt = load_gt_trajectory(data_base, scenario)

        for col, label in enumerate(col_labels):
            ax = axes[row, col]
            ax.axis("off")

            if col == 0:
                traj = gt
            else:
                mtype = model_types[col - 1]
                ckpt_dir = find_ckpt_dir(results_dir, mtype, scenario)
                traj = load_rollout_trajectory(ckpt_dir, scenario) if ckpt_dir else None

            if traj is None:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                continue

            # Pick middle time frame for display
            t = t_frames[len(t_frames) // 2]
            t_idx = min(t, traj.shape[0] - 1)
            frame = traj[t_idx]

            vmin, vmax = gt[t_idx].min() if gt is not None else frame.min(), \
                         gt[t_idx].max() if gt is not None else frame.max()
            im = ax.imshow(frame, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="equal")

            if row == 0:
                ax.set_title(label, fontsize=9)
            if col == 0:
                ax.set_ylabel(scenario, rotation=90, labelpad=2, fontsize=9)

    plt.suptitle("Voltage fields at mid-rollout timestep", fontsize=10, y=1.01)
    plt.tight_layout()
    save_path = Path(out_dir) / "fig2_rollout_comparison.pdf"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ─── Figure 3: Activation / repolarization maps ─────────────────────────────

def fig3_activation_maps(scenarios, results_dir, phen_dir, out_dir):
    """
    For each scenario: GT act map | PINO act map | Ours act map | error heatmap.
    """
    from src.eval.metrics_phenotype import hard_activation_time

    n_rows = len(scenarios)
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, 2.8 * n_rows), squeeze=False)

    col_titles = ["GT", "PINO", "PhenoPINO", "Abs. Error"]

    for row, scenario in enumerate(scenarios):
        # GT labels
        gt_label_path = Path(phen_dir) / scenario / "phenotype_labels_full_101_1.0.pt"
        if not gt_label_path.exists():
            for col in range(4):
                axes[row, col].axis("off")
                axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                    transform=axes[row, col].transAxes)
            continue

        gt_labels = torch.load(gt_label_path, map_location="cpu")
        act_gt = gt_labels["act_map"].numpy()  # [H, W]

        # Predicted maps from checkpoints
        act_maps = {"pino": None, "phenopino": None}
        for mtype in ["pino", "phenopino"]:
            ckpt_dir = find_ckpt_dir(results_dir, mtype, scenario)
            if ckpt_dir:
                metrics_path = Path(ckpt_dir) / "rollout_metrics.json"
                if metrics_path.exists():
                    # Placeholder: ideally save act map during eval
                    pass

        vmin, vmax = act_gt.min(), act_gt.max()

        for col, (label, act_arr) in enumerate(
            zip(col_titles, [act_gt, act_maps.get("pino"), act_maps.get("phenopino"), None])
        ):
            ax = axes[row, col]
            ax.axis("off")
            if row == 0:
                ax.set_title(label, fontsize=9)
            if col == 0:
                ax.set_ylabel(scenario, rotation=90, labelpad=2, fontsize=9)

            if col == 3:  # error map
                if act_maps.get("phenopino") is not None:
                    err = np.abs(act_maps["phenopino"] - act_gt)
                    ax.imshow(err, cmap="hot_r", aspect="equal")
            elif act_arr is not None:
                ax.imshow(act_arr, cmap="jet", vmin=vmin, vmax=vmax, aspect="equal")
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)

    plt.suptitle("Activation time maps (ms)", fontsize=10, y=1.01)
    plt.tight_layout()
    save_path = Path(out_dir) / "fig3_activation_maps.pdf"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ─── Figure 4: Long-horizon error accumulation ──────────────────────────────

def fig4_error_accumulation(scenarios, model_types, results_dir, out_dir):
    """
    Line plots: RMSE / act MAE / rep MAE vs rollout step for each model.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    metric_keys = ["rmse_per_t", "act_err_per_t", "rep_err_per_t"]
    metric_labels = ["Field RMSE", "Activation MAE (ms)", "Repolarization MAE (ms)"]

    for ax, mkey, mlabel in zip(axes, metric_keys, metric_labels):
        for mtype in model_types:
            color = MODEL_COLORS.get(MODEL_LABELS.get(mtype, mtype), "gray")
            label = MODEL_LABELS.get(mtype, mtype)
            for scenario in scenarios[:1]:  # representative scenario
                ckpt_dir = find_ckpt_dir(results_dir, mtype, scenario)
                if ckpt_dir is None:
                    continue
                curves_path = Path(ckpt_dir) / "error_accumulation.json"
                if not curves_path.exists():
                    continue
                curves = load_json(str(curves_path))
                if mkey in curves:
                    y = np.array(curves[mkey])
                    x = np.arange(len(y))
                    ax.plot(x, y, label=label, color=color)

        ax.set_xlabel("Rollout step")
        ax.set_ylabel(mlabel)
        ax.set_title(f"{mlabel} vs rollout step")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = Path(out_dir) / "fig4_error_accumulation.pdf"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ─── Figure 5: Sparse supervision ──────────────────────────────────────────

def fig5_sparse_supervision(results_dir, scenario, out_dir):
    """
    X-axis: supervision ratio. Y-axis: rollout RMSE / act MAE.
    Two lines: PINO vs PhenoPINO.
    """
    ratios = [1.0, 0.5, 0.25, 0.1]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    metrics_to_plot = [("rmse", "Rollout RMSE"), ("act_mae", "Activation MAE (ms)")]

    for ax, (mkey, mlabel) in zip(axes, metrics_to_plot):
        for mtype, color in [("pino", MODEL_COLORS["PINO"]),
                              ("phenopino", MODEL_COLORS["PhenoPINO"])]:
            vals = []
            for ratio in ratios:
                pattern = f"{mtype}_{scenario}_ratio{ratio}"
                ckpt_dir = None
                base = Path(results_dir) / "checkpoints"
                for d in sorted(base.iterdir()):
                    if d.is_dir() and d.name.startswith(pattern):
                        ckpt_dir = str(d)
                        break

                if ckpt_dir:
                    mp = Path(ckpt_dir) / "rollout_metrics.json"
                    m = load_json(str(mp)) if mp.exists() else {}
                    vals.append(m.get(mkey, np.nan))
                else:
                    vals.append(np.nan)

            label = MODEL_LABELS.get(mtype, mtype)
            ax.plot(ratios, vals, "o-", label=label, color=color)

        ax.set_xlabel("Supervision ratio")
        ax.set_ylabel(mlabel)
        ax.set_title(f"Sparse supervision: {mlabel}")
        ax.legend()
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = Path(out_dir) / "fig5_sparse_supervision.pdf"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ─── Figure 6: Resolution transfer ──────────────────────────────────────────

def fig6_resolution_transfer(results_dir, scenario, out_dir):
    """
    X-axis: test resolution scale. Y-axis: RMSE / act MAE.
    Two lines: PINO vs PhenoPINO.
    """
    scales = [1.0, 1.25, 2.5, 5.0, 10.0]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    metrics_to_plot = [("rmse", "Rollout RMSE"), ("act_mae", "Activation MAE (ms)")]

    for ax, (mkey, mlabel) in zip(axes, metrics_to_plot):
        for mtype, color in [("pino", MODEL_COLORS["PINO"]),
                              ("phenopino", MODEL_COLORS["PhenoPINO"])]:
            vals = []
            for scale in scales:
                pattern = f"{mtype}_{scenario}_scale{scale}"
                ckpt_dir = None
                base = Path(results_dir) / "checkpoints"
                for d in sorted(base.iterdir()):
                    if d.is_dir() and d.name.startswith(pattern):
                        ckpt_dir = str(d)
                        break
                if ckpt_dir:
                    mp = Path(ckpt_dir) / "rollout_metrics.json"
                    m = load_json(str(mp)) if mp.exists() else {}
                    vals.append(m.get(mkey, np.nan))
                else:
                    vals.append(np.nan)

            label = MODEL_LABELS.get(mtype, mtype)
            ax.plot(scales, vals, "o-", label=label, color=color)

        ax.set_xlabel("Test resolution scale (× train)")
        ax.set_ylabel(mlabel)
        ax.set_title(f"Resolution transfer: {mlabel}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = Path(out_dir) / "fig6_resolution_transfer.pdf"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="outputs")
    parser.add_argument("--phen_dir",    default="data/processed/phenotype_labels")
    parser.add_argument(
        "--data_base",
        default="datasets_2/openCARP_Data",
        help="Per-scenario folder parent containing Full_Set_* / eval tensors",
    )
    parser.add_argument("--out_dir",     default="outputs/figures")
    parser.add_argument("--scenario",    default="planar")
    args = parser.parse_args()

    out_dir = Path(WORKSPACE / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_dir  = WORKSPACE / args.results_dir
    phen_dir     = WORKSPACE / args.phen_dir
    data_base    = WORKSPACE / args.data_base

    scenarios    = ["planar", "centrifugal", "spiral", "chaotic"]
    model_types  = ["fno", "pino", "phenopino"]

    print("Generating paper figures...")

    fig2_rollout_comparison(scenarios, model_types[1:], str(data_base),
                            str(results_dir), str(out_dir))

    fig3_activation_maps(scenarios, str(results_dir), str(phen_dir), str(out_dir))

    fig4_error_accumulation(scenarios, model_types, str(results_dir), str(out_dir))

    fig5_sparse_supervision(str(results_dir), args.scenario, str(out_dir))

    fig6_resolution_transfer(str(results_dir), args.scenario, str(out_dir))

    print(f"\nAll figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
