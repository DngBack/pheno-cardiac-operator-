"""
PhenoPINO training script.

Two-stage training:
  Stage I  (init_epochs)  : trajectory loss only  (L_traj)
  Stage II (pino_epochs)  : PINO loss             (L_traj + λ_pde·L_pde + λ_bc·L_bc + λ_ic·L_ic)
  Stage III(pheno_epochs) : full PhenoPINO loss   (above + λ_phen·L_phen, with curriculum warm-up)

Reuses FNO model and physics losses from CardiacEP-PINOS.
Adds PhenotypeLoss from src/phenotype_loss.py.

Usage
-----
python scripts/train_phenopino.py \
    --data_path  CardiacEP-PINOS/Data/Example_datasets/planar/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ \
    --phen_dir   data/processed/phenotype_labels/planar \
    --scenario   planar \
    --config     configs/phenopino_default.yaml \
    --out_dir    outputs/checkpoints/phenopino_planar \
    [--phys]     [--ablation_config configs/ablations/pino_plus_act.yaml] \
    [--supervision_ratio 1.0]
"""

import sys
import os
import argparse
import json
import random
import re
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml
import numpy as np

# ─── Repo paths ───────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).resolve().parent.parent
CARDIACEP = WORKSPACE / "CardiacEP-PINOS"

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(CARDIACEP))

# ─── Compatibility patches (must come before AP_neuralop_utils imports) ───────
from src.compat import _patch_neuralop_losses  # noqa: F401

# ─── CardiacEP-PINOS imports ──────────────────────────────────────────────────
from neuralop.models import FNO
from neuralop.layers.embeddings import GridEmbeddingND
from neuralop.training import AdamW
from neuralop.losses import MSELoss
from neuralop.utils import count_model_params

from AP_neuralop_utils import load_2D_AP
from AP_neuralop_utils import (
    RMSELoss, LpLoss, APLoss, APFFTLoss,
    WeightedSumLoss, ICLoss, BCNeumann,
)

# ─── PhenoPINO imports ────────────────────────────────────────────────────────
from src.phenotype_loss import PhenotypeLoss, PhenotypeWeightScheduler
from src.utils.sparse_masking import mask_phenotype_labels

# ─── Logging helper ──────────────────────────────────────────────────────────


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# ─── Config loading ──────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = merge_configs(merged[k], v)
        else:
            merged[k] = v
    return merged


# ─── Dataset info parsing ─────────────────────────────────────────────────────

def parse_dataset_info(info_path: str) -> dict:
    info = {}
    with open(info_path, "r") as f:
        for line in f:
            if line.startswith("Grid_resolution"):
                nums = re.findall(r"\d+\.?\d*", line)
                if nums:
                    info["dx"] = float(nums[0])
            elif line.startswith("Timestep resolution"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["delta_t"] = int(nums[0])
            elif line.startswith("Training data shapes:"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["n_train"] = int(nums[0])
                    info["train_res"] = int(nums[3])
            elif line.startswith("Input-Output pairs"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["time_frames"] = int(nums[0])
            elif line.startswith("Testing data shapes:"):
                nums = re.findall(r"\d+", line)
                if nums:
                    info["n_test"] = int(nums[0])
            elif line.startswith("Resting potential"):
                nums = re.findall(r"-?\d+\.\d+", line)
                if len(nums) >= 2:
                    info["V_rest"] = float(nums[0])
                    info["V_amp"] = float(nums[1])
    return info


# ─── Phenotype label loading ──────────────────────────────────────────────────

def load_phenotype_labels(
    phen_dir: str,
    split: str,
    grid: int,
    conmul: float,
) -> dict | None:
    """
    Load pre-computed phenotype labels for a given split.

    Returns None if label files don't exist yet (graceful degradation).
    """
    if phen_dir is None:
        return None

    phen_path = Path(phen_dir) / f"phenotype_labels_{split}_{grid}_{conmul}.pt"
    if not phen_path.exists():
        print(f"[warn] Phenotype labels not found at {phen_path}")
        print("       Run scripts/build_phenotype_labels.py first.")
        return None

    labels = torch.load(phen_path, map_location="cpu")
    print(f"Loaded phenotype labels from {phen_path}")
    for k, v in labels.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}  mean={v.float().nanmean():.3f}")
    return labels


# ─── PhenoPINO DataLoader wrapper ─────────────────────────────────────────────

class PhenoDataset(torch.utils.data.Dataset):
    """
    Wraps a TensorDataset and attaches per-sample phenotype labels.

    If phen_labels is None, phenotype supervision is skipped.
    """

    def __init__(self, base_dataset, phen_labels: dict | None = None):
        self.base = base_dataset
        self.phen_labels = phen_labels

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        if isinstance(sample, dict):
            item = dict(sample)
        else:
            # TensorDataset returns (x, y) tuples
            item = {"x": sample[0], "y": sample[1]}

        if self.phen_labels is not None:
            item["phen_labels"] = {
                k: v[idx] if isinstance(v, torch.Tensor) and v.shape[0] == len(self.base) else v
                for k, v in self.phen_labels.items()
            }
        else:
            item["phen_labels"] = None
        return item


# ─── Training loop ────────────────────────────────────────────────────────────

def train_one_epoch(
    model, loader, optimizer, scheduler,
    traj_loss_fn, physics_loss_fn, pheno_loss_fn,
    cfg, epoch, device,
    lambda_pde=0.0, lambda_bc=0.0, lambda_ic=0.0,
    lambda_phen=0.0,
    ic_loss_fn=None, bc_loss_fn=None,
    supervision_ratio=1.0,
) -> dict:
    """Run one training epoch, return dict of mean losses."""
    model.train()

    totals = dict(
        total=0.0, traj=0.0, pde=0.0, bc=0.0, ic=0.0,
        phen=0.0, act=0.0, rep=0.0, cv=0.0, dyn=0.0,
        n_batches=0,
    )

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)

        optimizer.zero_grad()
        y_pred = model(x)

        # Trajectory loss
        L_traj = traj_loss_fn(y_pred, y)
        loss = L_traj
        totals["traj"] += L_traj.item()

        # PDE / physics losses (Stage II+)
        if physics_loss_fn is not None and lambda_pde > 0:
            L_pde = physics_loss_fn(y_pred=y_pred)
            loss = loss + lambda_pde * L_pde
            totals["pde"] += L_pde.item()

        if bc_loss_fn is not None and lambda_bc > 0:
            try:
                L_bc = bc_loss_fn(y_pred=y_pred, y=y)
            except TypeError:
                L_bc = bc_loss_fn(y_pred=y_pred, x=x)
            loss = loss + lambda_bc * L_bc
            totals["bc"] += L_bc.item()

        if ic_loss_fn is not None and lambda_ic > 0:
            try:
                L_ic = ic_loss_fn(y_pred=y_pred, y=y)
            except TypeError:
                L_ic = ic_loss_fn(y_pred=y_pred, x=x)
            loss = loss + lambda_ic * L_ic
            totals["ic"] += L_ic.item()

        # Phenotype losses (Stage III)
        phen_labels = batch.get("phen_labels")
        if pheno_loss_fn is not None and lambda_phen > 0 and phen_labels is not None:
            # Apply sparse masking if needed
            if supervision_ratio < 1.0:
                phen_labels = mask_phenotype_labels(phen_labels, supervision_ratio, device=device)

            V_hat = y_pred[:, 0]  # [B, T, H, W] — voltage channel
            phen_losses = pheno_loss_fn(V_hat, phen_labels)
            L_phen = phen_losses["loss_phen"]
            loss = loss + lambda_phen * L_phen

            totals["phen"] += L_phen.item()
            for k in ["loss_act", "loss_rep", "loss_cv", "loss_dyn"]:
                if k in phen_losses:
                    totals[k.replace("loss_", "")] += phen_losses[k].item()

        loss.backward()
        if cfg["training"].get("grad_clip"):
            nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
        optimizer.step()
        scheduler.step()

        totals["total"] += loss.item()
        totals["n_batches"] += 1

    n = max(1, totals["n_batches"])
    return {k: v / n for k, v in totals.items() if k != "n_batches"}


@torch.no_grad()
def evaluate(model, loader, traj_loss_fn, data_processor, device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        x = batch["x"].to(device) if isinstance(batch, dict) else batch[0].to(device)
        y = batch["y"].to(device) if isinstance(batch, dict) else batch[1].to(device)
        y_pred = model(x)
        total += traj_loss_fn(y_pred, y).item()
        n += 1
    return total / max(1, n)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train PhenoPINO model")
    parser.add_argument("--data_path", required=True, help="Path to scenario dataset folder")
    parser.add_argument("--phen_dir", default=None, help="Path to phenotype label folder")
    parser.add_argument("--scenario", default=None, help="Scenario name (for logging)")
    parser.add_argument("--config", default="configs/phenopino_default.yaml",
                        help="Base config YAML")
    parser.add_argument("--ablation_config", default=None,
                        help="Ablation override config YAML")
    parser.add_argument("--out_dir", default="outputs/checkpoints/phenopino",
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--phys", action="store_true",
                        help="Enable physics (PDE) loss in Stage II")
    parser.add_argument("--supervision_ratio", type=float, default=1.0,
                        help="Phenotype label supervision ratio (0-1)")
    parser.add_argument("--eval_res", type=int, default=101)
    parser.add_argument("--conmul", type=float, default=1.0)
    args = parser.parse_args()

    # --- Load and merge configs ---
    # Always start from the default config, then layer override configs on top
    default_cfg_path = WORKSPACE / "configs" / "phenopino_default.yaml"
    cfg = load_config(default_cfg_path) if default_cfg_path.exists() else {}

    # Layer the user-specified config on top
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = WORKSPACE / args.config
    if config_path.exists():
        user_cfg = load_config(config_path)
        cfg = merge_configs(cfg, user_cfg)

    if args.ablation_config:
        abl_cfg_path = Path(args.ablation_config)
        if not abl_cfg_path.is_absolute():
            abl_cfg_path = WORKSPACE / args.ablation_config
        if abl_cfg_path.exists():
            abl_cfg = load_config(abl_cfg_path)
            cfg = merge_configs(cfg, abl_cfg)

    # --- Output directory ---
    timestamp = datetime.now().strftime("%d_%m_%Y-%H_%M")
    scenario_name = args.scenario or Path(args.data_path).parts[-3]
    ablation_tag = Path(args.ablation_config).stem if args.ablation_config else "full"
    out_dir = Path(args.out_dir) / f"{scenario_name}_{ablation_tag}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Logging ---
    log_file = open(out_dir / "training_log.txt", "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    print(f"PhenoPINO training run: {out_dir}")
    print(f"Config: {cfg}")

    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["training"]["seed"])
    np.random.seed(cfg["training"]["seed"])
    random.seed(cfg["training"]["seed"])

    # --- Parse dataset info ---
    info_file = os.path.join(
        args.data_path, f"dataset_info_{args.eval_res}_{args.conmul}.txt"
    )
    info = parse_dataset_info(info_file)
    print(f"Dataset info: {info}")

    delta_t = info.get("delta_t", 5)
    n_train = info.get("n_train", 100)
    n_test  = info.get("n_test", 30)
    train_res = info.get("train_res", args.eval_res)
    time_frames = info.get("time_frames", cfg.get("data", {}).get("frames", 5))
    V_rest = info.get("V_rest", 0.0)
    V_amp  = info.get("V_amp", 1.0)
    dx = info.get("dx", 10.0 / (train_res - 1))
    time_boundary = float(delta_t) * (time_frames - 1)

    # --- Data loaders ---
    train_loader, test_loaders, data_processor = load_2D_AP(
        n_train=n_train,
        batch_size=cfg["data"]["batch_size"],
        train_resolution=train_res,
        test_resolutions=[args.eval_res],
        n_tests=[n_test],
        test_batch_sizes=[cfg["data"]["batch_size_test"]],
        data_root=Path(args.data_path).resolve(),
        dataset_name="2D_AP",
        cm_train=args.conmul,
        cm_tests=[args.conmul],
        encode_input=False,
        encode_output=False,
    )
    data_processor = data_processor.to(device)

    # --- Phenotype labels ---
    phen_labels_train = load_phenotype_labels(
        args.phen_dir, "train", train_res, args.conmul
    )
    phen_labels_test = load_phenotype_labels(
        args.phen_dir, "test", args.eval_res, args.conmul
    )

    # Wrap base train dataset with phenotype labels
    base_train_ds = train_loader.dataset
    pheno_train_ds = PhenoDataset(base_train_ds, phen_labels_train)
    pheno_train_loader = DataLoader(
        pheno_train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # --- Model ---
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
    print(f"Model parameters: {count_model_params(model):,}")

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    total_epochs = (
        cfg["training"]["init_epochs"]
        + cfg["training"]["pino_epochs"]
        + cfg["training"]["pheno_epochs"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    # --- Loss functions ---
    traj_loss_fn = LpLoss(d=2, p=2)
    D_scaled = cfg["physics"]["D"] * args.conmul

    physics_loss_fn = APLoss(
        k=cfg["physics"]["k"],
        a=cfg["physics"]["a"],
        epsilon=cfg["physics"]["epsilon"],
        mu1=cfg["physics"]["mu1"],
        mu2=cfg["physics"]["mu2"],
        b=cfg["physics"]["b"],
        D=D_scaled,
        method="finite_difference",
        delta_t=delta_t,
        Lt=time_boundary,
        dx=dx,
        dy=dx,
        t_scale=cfg["data"]["t_scale"],
        V_rest=V_rest,
        V_amp=V_amp,
    ) if args.phys else None

    ic_loss_fn = ICLoss() if args.phys else None
    bc_loss_fn = BCNeumann() if args.phys else None

    pheno_loss_fn = PhenotypeLoss(
        alpha_act=cfg["phenotype"]["alpha_act"],
        alpha_rep=cfg["phenotype"]["alpha_rep"],
        alpha_cv=cfg["phenotype"]["alpha_cv"],
        alpha_dyn=cfg["phenotype"]["alpha_dyn"],
        beta_act=cfg["phenotype"]["beta_act"],
        beta_rep=cfg["phenotype"]["beta_rep"],
        eps_cv=cfg["phenotype"]["eps_cv"],
        wavefront_threshold=cfg["data"]["wavefront_threshold"],
    )

    phen_scheduler = PhenotypeWeightScheduler(
        lambda_max=cfg["loss"]["lambda_phen_max"],
        warmup_epochs=cfg["loss"]["warmup_epochs"],
    )

    # --- Training loop ---
    log_entries = []
    best_val_loss = float("inf")

    init_epochs   = cfg["training"]["init_epochs"]
    pino_epochs   = cfg["training"]["pino_epochs"]
    pheno_epochs  = cfg["training"]["pheno_epochs"]
    total_e       = init_epochs + pino_epochs + pheno_epochs

    for epoch in range(1, total_e + 1):
        # Determine current stage
        if epoch <= init_epochs:
            stage = "stage1"
            lam_pde, lam_bc, lam_ic, lam_phen = 0.0, 0.0, 0.0, 0.0
        elif epoch <= init_epochs + pino_epochs:
            stage = "stage2"
            lam_pde = cfg["loss"]["lambda_pde"] if args.phys else 0.0
            lam_bc  = cfg["loss"]["lambda_bc"]  if args.phys else 0.0
            lam_ic  = cfg["loss"]["lambda_ic"]  if args.phys else 0.0
            lam_phen = 0.0
        else:
            stage = "stage3"
            lam_pde = cfg["loss"]["lambda_pde"] if args.phys else 0.0
            lam_bc  = cfg["loss"]["lambda_bc"]  if args.phys else 0.0
            lam_ic  = cfg["loss"]["lambda_ic"]  if args.phys else 0.0
            phen_epoch = epoch - init_epochs - pino_epochs
            lam_phen = phen_scheduler.get(phen_epoch)

        t0 = time.time()
        train_metrics = train_one_epoch(
            model=model,
            loader=pheno_train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            traj_loss_fn=traj_loss_fn,
            physics_loss_fn=physics_loss_fn,
            pheno_loss_fn=pheno_loss_fn,
            cfg=cfg,
            epoch=epoch,
            device=device,
            lambda_pde=lam_pde,
            lambda_bc=lam_bc,
            lambda_ic=lam_ic,
            lambda_phen=lam_phen,
            ic_loss_fn=ic_loss_fn,
            bc_loss_fn=bc_loss_fn,
            supervision_ratio=args.supervision_ratio,
        )
        elapsed = time.time() - t0

        # Evaluate on test set
        test_key = (args.eval_res, args.conmul)
        if test_key in test_loaders and epoch % cfg["training"]["eval_interval"] == 0:
            val_loss = evaluate(model, test_loaders[test_key], traj_loss_fn, data_processor, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), out_dir / "best_model_state_dict.pt")
        else:
            val_loss = None

        # Log
        entry = {
            "epoch": epoch,
            "stage": stage,
            "elapsed_s": round(elapsed, 2),
            "lambda_phen": round(lam_phen, 5),
            **{k: round(v, 6) for k, v in train_metrics.items() if k != "n_batches"},
        }
        if val_loss is not None:
            entry["val_loss"] = round(val_loss, 6)
        log_entries.append(entry)

        if epoch % cfg["training"]["eval_interval"] == 0 or epoch == 1:
            print(
                f"[{stage}] Epoch {epoch:4d}/{total_e} | "
                f"total={train_metrics['total']:.4f} "
                f"traj={train_metrics['traj']:.4f} "
                f"pde={train_metrics['pde']:.4f} "
                f"phen={train_metrics['phen']:.4f} "
                f"λ_phen={lam_phen:.4f} "
                f"({elapsed:.1f}s)"
            )

    # --- Save final checkpoint and logs ---
    torch.save(model.state_dict(), out_dir / "final_model_state_dict.pt")
    with open(out_dir / "training_metrics.json", "w") as f:
        json.dump(log_entries, f, indent=2)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to: {out_dir}")

    sys.stdout = sys.__stdout__
    log_file.close()


if __name__ == "__main__":
    main()
