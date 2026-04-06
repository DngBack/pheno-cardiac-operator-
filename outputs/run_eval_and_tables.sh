#!/bin/bash
# Run evaluation, collect tables, and generate figures after training completes.
# Usage: bash outputs/run_eval_and_tables.sh
set -e
WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WORKSPACE"
PYTHON="/home/admin1/miniconda3/envs/lscrc/bin/python3"
SCENARIOS="planar centrifugal spiral chaotic"
GRID=101
CONMUL=1.0

echo "=== Post-training evaluation: $(date) ==="

# ─── 1. Build full evaluation set tensors (eval_full files) ───────────────────
echo "=== Step 1: Build full eval sets ==="
for S in $SCENARIOS; do
    DATA_DIR="data/raw/${S}"
    $PYTHON CardiacEP-PINOS/Data/data_constructor_openCARP.py \
        -f "$DATA_DIR" -r 101 -tr 0.0 -tl 200 -ts 5 -iw 5 -ow 5 -ch 2 2>/dev/null || true
done

# ─── 2. Evaluate FNO and PINO checkpoints ─────────────────────────────────────
echo "=== Step 2: Evaluate FNO/PINO baselines ==="
for MODEL in fno pino; do
    for S in $SCENARIOS; do
        CKPT_GLOB="outputs/checkpoints/${MODEL}_${S}_*"
        for CKPT_DIR in $CKPT_GLOB; do
            [ -d "$CKPT_DIR" ] || continue
            CKPT="$CKPT_DIR/best_model_state_dict.pt"
            [ -f "$CKPT" ] || continue
            EVAL_PATH="datasets_2/openCARP_Data/${S}/Full_Set_200_frames_5_inputsteps_5_outputsteps"
            [ -d "$EVAL_PATH" ] || continue
            echo "Evaluating $MODEL $S..."
            $PYTHON scripts/eval_phenopino.py \
                --ckpt "$CKPT" \
                --eval_path "$EVAL_PATH" \
                --config configs/phenopino_default.yaml \
                --eval_res $GRID --conmul $CONMUL \
                2>/dev/null || echo "  [skip] $CKPT"
        done
    done
done

# ─── 3. Evaluate PhenoPINO checkpoints ───────────────────────────────────────
echo "=== Step 3: Evaluate PhenoPINO ==="
for S in $SCENARIOS; do
    CKPT_GLOB="outputs/checkpoints/phenopino/${S}_*"
    for CKPT_DIR in $CKPT_GLOB; do
        [ -d "$CKPT_DIR" ] || continue
        CKPT="$CKPT_DIR/best_model_state_dict.pt"
        [ -f "$CKPT" ] || continue
        EVAL_PATH="datasets_2/openCARP_Data/${S}/Full_Set_200_frames_5_inputsteps_5_outputsteps"
        [ -d "$EVAL_PATH" ] || continue
        echo "Evaluating phenopino $S..."
        $PYTHON scripts/eval_phenopino.py \
            --ckpt "$CKPT" \
            --eval_path "$EVAL_PATH" \
            --config configs/phenopino_default.yaml \
            --eval_res $GRID --conmul $CONMUL \
            2>/dev/null || echo "  [skip] $CKPT"
    done
done

# ─── 4. Collect results into tables ──────────────────────────────────────────
echo "=== Step 4: Collect results ==="
$PYTHON scripts/collect_results.py \
    --results_dir outputs/checkpoints \
    --out_dir outputs/metrics \
    --scenarios $SCENARIOS

# ─── 5. Generate paper figures ────────────────────────────────────────────────
echo "=== Step 5: Generate figures ==="
$PYTHON scripts/make_figures.py \
    --results_dir outputs \
    --out_dir outputs/figures

echo "=== All done: $(date) ==="
echo "Tables: outputs/metrics/"
echo "Figures: outputs/figures/"