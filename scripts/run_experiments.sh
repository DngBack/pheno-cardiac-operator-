#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# PhenoPINO experiment runner
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   bash scripts/run_experiments.sh [STEP]
#
# Steps:
#   0  — simulate AP data (if real openCARP data unavailable)
#   1  — build phenotype labels
#   2  — train FNO baselines (no physics, all 4 scenarios)
#   3  — train PINO baselines (with physics, all 4 scenarios)
#   4  — train PhenoPINO (all 4 scenarios)
#   5  — evaluate all models (rollout + phenotype metrics)
#   6  — ablation study
#   7  — sparse supervision experiment
#   8  — OOD transfer experiment
#   all — run all steps 0-5
# ─────────────────────────────────────────────────────────────────────────────

set -e
WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WORKSPACE"

DATA_BASE="datasets_2/openCARP_Data"
PHEN_DIR="data/processed/phenotype_labels"
CFG="configs/phenopino_default.yaml"
SCENARIOS=("planar" "centrifugal" "spiral" "chaotic")
GRID=101
CONMUL=1.0
PYTHON="/home/admin1/miniconda3/envs/lscrc/bin/python3"

STEP="${1:-all}"

# ─────────────────────────────
# Step 0: Simulate AP data
# ─────────────────────────────
run_step0() {
    echo "=== Step 0: Simulate AP data ==="
    $PYTHON scripts/simulate_ap.py \
        --scenario planar centrifugal spiral chaotic \
        --grid "$GRID" \
        --frames 200 \
        --dt_save_ms 5.0 \
        --substeps 50 \
        --out_dir data/raw
    echo "Done: AP data saved to data/raw/"
}

# ─────────────────────────────
# Step 1: Build phenotype labels
# ─────────────────────────────
run_step1() {
    echo "=== Step 1: Build phenotype labels ==="
    $PYTHON scripts/build_phenotype_labels.py \
        --data_dir "$DATA_BASE" \
        --scenarios "${SCENARIOS[@]}" \
        --out_dir "$PHEN_DIR" \
        --grid "$GRID" \
        --t_res 5.0
    echo "Done: Labels saved to $PHEN_DIR"
}

# ─────────────────────────────
# Step 2: Train FNO baselines
# ─────────────────────────────
run_step2() {
    echo "=== Step 2: Train FNO baselines ==="
    for S in "${SCENARIOS[@]}"; do
        DATA="$DATA_BASE/$S/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
        echo "--- FNO: $S ---"
        $PYTHON CardiacEP-PINOS/PINO_Train.py \
            -d "$DATA" \
            -ch 2 \
            -epini 200 \
            -ep 0 \
            -ba 8 \
            -r "outputs/checkpoints/fno_$S" \
            -frame 5
    done
    echo "Done: FNO baselines trained."
}

# ─────────────────────────────
# Step 3: Train PINO baselines
# ─────────────────────────────
run_step3() {
    echo "=== Step 3: Train PINO baselines ==="
    for S in "${SCENARIOS[@]}"; do
        DATA="$DATA_BASE/$S/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
        echo "--- PINO: $S ---"
        $PYTHON CardiacEP-PINOS/PINO_Train.py \
            -d "$DATA" \
            -ch 2 \
            -epini 100 \
            -ep 200 \
            -ba 8 \
            -phys \
            -adapt 1.0 \
            -r "outputs/checkpoints/pino_$S" \
            -frame 5
    done
    echo "Done: PINO baselines trained."
}

# ─────────────────────────────
# Step 4: Train PhenoPINO
# ─────────────────────────────
run_step4() {
    echo "=== Step 4: Train PhenoPINO ==="
    for S in "${SCENARIOS[@]}"; do
        DATA="$DATA_BASE/$S/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
        echo "--- PhenoPINO: $S ---"
        $PYTHON scripts/train_phenopino.py \
            --data_path "$DATA" \
            --phen_dir  "$PHEN_DIR/$S" \
            --scenario  "$S" \
            --config    "$CFG" \
            --out_dir   "outputs/checkpoints/phenopino" \
            --phys \
            --supervision_ratio 1.0
    done
    echo "Done: PhenoPINO models trained."
}

# ─────────────────────────────
# Step 5: Evaluate all models
# ─────────────────────────────
run_step5() {
    echo "=== Step 5: Evaluate all models ==="
    for S in "${SCENARIOS[@]}"; do
        EVAL_DATA="$DATA_BASE/$S/Full_Set_200_frames_5_inputsteps_5_outputsteps"
        for MODEL_TYPE in fno pino phenopino; do
            CKPT_DIR="outputs/checkpoints/${MODEL_TYPE}_${S}"
            if [ -d "$CKPT_DIR" ]; then
                CKPT=$(find "$CKPT_DIR" -name "best_model_state_dict.pt" | head -1)
                if [ -n "$CKPT" ]; then
                    echo "--- Eval: $MODEL_TYPE $S ---"
                    $PYTHON scripts/eval_phenopino.py \
                        --ckpt      "$CKPT" \
                        --eval_path "$EVAL_DATA" \
                        --config    "$CFG" \
                        --eval_res  "$GRID" \
                        --conmul    "$CONMUL"
                fi
            fi
        done
    done
    echo "Done: All evaluations complete."
}

# ─────────────────────────────
# Step 6: Ablation study
# ─────────────────────────────
run_step6() {
    echo "=== Step 6: Ablation study ==="
    S="planar"   # run ablation on one representative scenario first
    DATA="$DATA_BASE/$S/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
    for ABL in pino_plus_act pino_plus_act_rep pino_plus_act_rep_dyn phenopino_full; do
        echo "--- Ablation: $ABL ---"
        $PYTHON scripts/train_phenopino.py \
            --data_path      "$DATA" \
            --phen_dir       "$PHEN_DIR/$S" \
            --scenario       "$S" \
            --config         "$CFG" \
            --ablation_config "configs/ablations/${ABL}.yaml" \
            --out_dir        "outputs/checkpoints/ablation_$S" \
            --phys
    done
}

# ─────────────────────────────
# Step 7: Sparse supervision
# ─────────────────────────────
run_step7() {
    echo "=== Step 7: Sparse supervision ==="
    S="planar"
    DATA="$DATA_BASE/$S/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
    for RATIO in 1.0 0.5 0.25 0.1; do
        echo "--- Supervision ratio: $RATIO ---"
        python scripts/train_phenopino.py \
            --data_path         "$DATA" \
            --phen_dir          "$PHEN_DIR/$S" \
            --scenario          "$S" \
            --config            "$CFG" \
            --out_dir           "outputs/checkpoints/sparse_supervision_$S" \
            --phys \
            --supervision_ratio "$RATIO"
    done
}

# ─────────────────────────────
# Step 8: OOD transfer
# ─────────────────────────────
run_step8() {
    echo "=== Step 8: OOD transfer ==="
    # Train on planar+centrifugal, test on stable
    echo "--- OOD: planar+centrifugal -> stable ---"
    # This requires multi-scenario dataset concatenation; placeholder:
    echo "[info] OOD experiment requires multi-scenario dataset support."
    echo "       Modify train_phenopino.py to accept multiple data_paths."
}

# ─────────────────────────────
# Dispatch
# ─────────────────────────────
case "$STEP" in
    0) run_step0 ;;
    1) run_step1 ;;
    2) run_step2 ;;
    3) run_step3 ;;
    4) run_step4 ;;
    5) run_step5 ;;
    6) run_step6 ;;
    7) run_step7 ;;
    8) run_step8 ;;
    all)
        run_step0
        run_step1
        run_step2
        run_step3
        run_step4
        run_step5
        ;;
    *)
        echo "Unknown step: $STEP"
        echo "Choose from: 0 1 2 3 4 5 6 7 8 all"
        exit 1
        ;;
esac
