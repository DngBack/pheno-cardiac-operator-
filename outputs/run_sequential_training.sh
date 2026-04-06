#!/bin/bash
# Sequential training runner - one job at a time to avoid GPU OOM
set -e
WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WORKSPACE"
PYTHON="/home/admin1/miniconda3/envs/lscrc/bin/python3"
SCENARIOS="planar centrifugal spiral chaotic"
BATCH=4

echo "=== Sequential Training Started: $(date) ==="

# FNO baselines (200 epochs, data only)
for S in $SCENARIOS; do
    DATA="datasets_2/openCARP_Data/${S}/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
    LOG="outputs/logs/fno_${S}.log"
    echo "--- FNO: $S ---"
    $PYTHON CardiacEP-PINOS/PINO_Train.py \
        -d "$DATA" -ch 2 -epini 200 -ep 0 \
        -ba $BATCH -bt 2 -frame 5 \
        -r "outputs/checkpoints/fno_${S}" \
        > "$LOG" 2>&1
    echo "FNO $S done: $(date)"
done

# PINO baselines (100+200 epochs, with physics)
for S in $SCENARIOS; do
    DATA="datasets_2/openCARP_Data/${S}/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
    LOG="outputs/logs/pino_${S}.log"
    echo "--- PINO: $S ---"
    $PYTHON CardiacEP-PINOS/PINO_Train.py \
        -d "$DATA" -ch 2 -epini 100 -ep 200 \
        -ba $BATCH -bt 2 -frame 5 -phys -adapt 1.0 \
        -r "outputs/checkpoints/pino_${S}" \
        > "$LOG" 2>&1
    echo "PINO $S done: $(date)"
done

# PhenoPINO (100+100+200 epochs)
for S in $SCENARIOS; do
    DATA="datasets_2/openCARP_Data/${S}/0.8_trn-tst_200_frames_5_inputsteps_5_outputsteps_SEQ"
    PHEN="data/processed/phenotype_labels/${S}"
    LOG="outputs/logs/phenopino_${S}.log"
    echo "--- PhenoPINO: $S ---"
    $PYTHON scripts/train_phenopino.py \
        --data_path "$DATA" --phen_dir "$PHEN" \
        --scenario "$S" --phys \
        --eval_res 101 --conmul 1.0 \
        --out_dir "outputs/checkpoints/phenopino" \
        > "$LOG" 2>&1
    echo "PhenoPINO $S done: $(date)"
done

echo "=== All training complete: $(date) ==="
