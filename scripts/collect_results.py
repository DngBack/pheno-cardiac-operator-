"""
Collect and tabulate training results from all model checkpoints.

Reads Best_Model_Results.json (if present), else training_log.json (FNO/PINO) or
training_metrics.json (PhenoPINO median val_loss when stable), plus rollout_metrics.json
(from scripts/eval_phenopino.py) for rollout and phenotype columns.

Usage
-----
python scripts/collect_results.py \
    --results_dir outputs/checkpoints \
    --out_dir     outputs/metrics \
    --scenarios   planar centrifugal spiral chaotic
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np


WORKSPACE = Path(__file__).resolve().parent.parent
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from checkpoint_paths import (
    resolve_checkpoint_run_dir,
    p2p_rmse_from_training_log,
    p2p_rmse_from_phenopino_metrics,
    load_best_model_results_p2p,
)


# ─── Result loading helpers ──────────────────────────────────────────────────

def find_rollout_metrics(ckpt_dir: str, model_type: str, scenario: str) -> str | None:
    """Find rollout_metrics.json for a given model type and scenario (latest run)."""
    run_dir = resolve_checkpoint_run_dir(ckpt_dir, model_type, scenario)
    if run_dir is None:
        return None
    p = run_dir / "rollout_metrics.json"
    return str(p) if p.exists() else None


def p2p_rmse_for_run(
    ckpt_dir: str, model_type: str, scenario: str,
) -> tuple[float | None, str, str]:
    """
    P2P column from Best_Model_Results.json, else training logs.
    Returns (value, log message, p2p_source_kind) — kind explains whether numbers are comparable.
    """
    run_dir = resolve_checkpoint_run_dir(ckpt_dir, model_type, scenario)
    if run_dir is None:
        return None, "no_run_dir", "missing"

    best_json = run_dir / "Best_Model_Results.json"
    if best_json.exists():
        v = load_best_model_results_p2p(best_json)
        if v is not None:
            return v, "Best_Model_Results.json", "eval_json"

    if model_type in ("fno", "pino"):
        tl = run_dir / "training_log.json"
        if tl.exists():
            v = p2p_rmse_from_training_log(tl)
            if v is not None:
                return v, "training_log.json (min val RMSE)", "fno_pino_train_val_rmse"

    if model_type == "phenopino":
        tm = run_dir / "training_metrics.json"
        if tm.exists():
            v = p2p_rmse_from_phenopino_metrics(tm)
            if v is not None:
                return (
                    v,
                    "training_metrics.json (median val_loss)",
                    "phenopino_train_val_loss",
                )
            return (
                None,
                "training_metrics.json (val_loss unreliable; run eval_phenopino.py)",
                "unavailable",
            )

    return None, "missing", "missing"


def load_rollout_results(json_path: str) -> dict:
    """Load metrics from rollout_metrics.json."""
    with open(json_path) as f:
        return json.load(f)


# ─── Table builders ──────────────────────────────────────────────────────────

def build_table1(ckpt_dir: str, scenarios: list, out_dir: str):
    """
    Table 1: Main comparison.
    Rows: FNO, PINO, PhenoPINO
    Columns: P2P RMSE, Rollout RMSE, Act. MAE, Rep. MAE, Wavefront Dyn. Err
    Per scenario + summary row (median over scenarios for each metric).
    """
    rows = []
    model_types = ["fno", "pino", "phenopino"]
    model_labels = {"fno": "FNO", "pino": "PINO", "phenopino": "PhenoPINO (ours)"}

    for model_type in model_types:
        for scenario in scenarios:
            row = {"model": model_labels[model_type], "scenario": scenario}

            p2p_val, p2p_src, p2p_kind = p2p_rmse_for_run(ckpt_dir, model_type, scenario)
            row["p2p_rmse"] = p2p_val
            row["p2p_source_kind"] = p2p_kind
            if p2p_val is not None:
                print(f"  [{model_type}/{scenario}] p2p_rmse={p2p_val:.6g} ({p2p_src})")
            else:
                print(f"  [{model_type}/{scenario}] p2p_rmse: — ({p2p_src})")

            # Rollout + phenotype metrics (from scripts/eval_phenopino.py after rollout eval)
            rollout_path = find_rollout_metrics(ckpt_dir, model_type, scenario)
            if rollout_path:
                try:
                    rm = load_rollout_results(rollout_path)
                    row["rollout_rmse"] = rm.get("rmse", None)
                    row["act_mae"] = rm.get("act_mae", None)
                    row["rep_mae"] = rm.get("rep_mae", None)
                    row["wavefront_dyn_err"] = rm.get("wavefront_dyn_err", None)
                except Exception:
                    pass
            else:
                print(f"  [{model_type}/{scenario}] rollout: no rollout_metrics.json "
                      f"(run: python scripts/eval_phenopino.py ...)")

            rows.append(row)

    df = pd.DataFrame(rows)

    # Save full per-scenario table
    out_path = Path(out_dir) / "table1_per_scenario.csv"
    df.to_csv(out_path, index=False)
    print(f"Table 1 (per scenario) saved: {out_path}")

    # Averaged table
    numeric_cols = ["p2p_rmse", "rollout_rmse", "act_mae", "rep_mae", "wavefront_dyn_err"]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan

    # Median over scenarios: robust when one scenario has unstable validation loss
    df_avg = df.groupby("model")[numeric_cols].median().reset_index()
    out_path_avg = Path(out_dir) / "table1_averaged.csv"
    df_avg.to_csv(out_path_avg, index=False)
    print(f"Table 1 (median over scenarios) saved: {out_path_avg}")
    print(df_avg.to_string())
    kinds = df.groupby("model")["p2p_source_kind"].agg(lambda s: ",".join(sorted(set(s))))
    print(
        "\nNote: `p2p_rmse` mixes metrics (see `p2p_source_kind` in table1_per_scenario.csv). "
        "FNO/PINO use validation RMSE from training; PhenoPINO uses median val_loss when stable. "
        "Do not compare ~0.12 vs ~17 — they are not the same quantity. "
        "After `python scripts/eval_phenopino.py` for each checkpoint, use `rollout_rmse` "
        "(and optional field RMSE in rollout_metrics) for a fair comparison."
    )
    print("Per-model p2p_source_kind:", kinds.to_dict())

    return df, df_avg


def build_ablation_table(ckpt_dir: str, scenario: str, out_dir: str):
    """Table 4: Ablation study."""
    ablation_variants = [
        "pino",
        "pino_plus_act",
        "pino_plus_act_rep",
        "pino_plus_act_rep_dyn",
        "phenopino_full",
    ]
    labels = {
        "pino": "PINO (baseline)",
        "pino_plus_act": "+ L_act",
        "pino_plus_act_rep": "+ L_act + L_rep",
        "pino_plus_act_rep_dyn": "+ L_act + L_rep + L_dyn",
        "phenopino_full": "Full PhenoPINO",
    }

    rows = []
    for variant in ablation_variants:
        row = {"variant": labels.get(variant, variant)}
        rollout_path = find_rollout_metrics(
            str(Path(ckpt_dir) / f"ablation_{scenario}"), variant, scenario
        )
        if rollout_path:
            try:
                rm = load_rollout_results(rollout_path)
                row["rollout_rmse"] = rm.get("rmse", None)
                row["act_mae"] = rm.get("act_mae", None)
                row["rep_mae"] = rm.get("rep_mae", None)
            except Exception:
                pass
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = Path(out_dir) / f"table4_ablation_{scenario}.csv"
    df.to_csv(out_path, index=False)
    print(f"Table 4 (ablation) saved: {out_path}")
    print(df.to_string())
    return df


def build_sparse_supervision_table(ckpt_dir: str, scenario: str, out_dir: str):
    """Table 2: Sparse supervision."""
    ratios = [1.0, 0.5, 0.25, 0.1]
    rows = []
    for model_type in ["pino", "phenopino"]:
        for ratio in ratios:
            row = {"model": model_type, "ratio": ratio}
            pattern = f"*{scenario}*ratio{ratio}*"
            base = Path(ckpt_dir) / "sparse_supervision"
            for d in base.glob(pattern) if base.exists() else []:
                rp = d / "rollout_metrics.json"
                if rp.exists():
                    try:
                        rm = load_rollout_results(str(rp))
                        row["rollout_rmse"] = rm.get("rmse", None)
                        row["act_mae"] = rm.get("act_mae", None)
                    except Exception:
                        pass
            rows.append(row)

    df = pd.DataFrame(rows)
    out_path = Path(out_dir) / f"table2_sparse_supervision_{scenario}.csv"
    df.to_csv(out_path, index=False)
    print(f"Table 2 (sparse supervision) saved: {out_path}")
    return df


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect training results into tables")
    parser.add_argument("--results_dir", default="outputs/checkpoints")
    parser.add_argument("--out_dir",     default="outputs/metrics")
    parser.add_argument("--scenarios",   nargs="+",
                        default=["planar", "centrifugal", "spiral", "chaotic"])
    args = parser.parse_args()

    ckpt_dir = str(WORKSPACE / args.results_dir)
    out_dir  = str(WORKSPACE / args.out_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print("=== Table 1: Main Comparison ===")
    build_table1(ckpt_dir, args.scenarios, out_dir)

    print("\n=== Table 4: Ablation ===")
    build_ablation_table(ckpt_dir, "planar", out_dir)

    print("\n=== Table 2: Sparse Supervision ===")
    build_sparse_supervision_table(ckpt_dir, "planar", out_dir)

    print(f"\nAll tables saved to: {out_dir}")


if __name__ == "__main__":
    main()
