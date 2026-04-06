# PhenoPINO — Phenotype-Consistent Neural Operators for Cardiac Electrophysiology

**"Beyond PDE Fidelity: Phenotype-Consistent Neural Operators for Cardiac Electrophysiology"**

This repository implements PhenoPINO, a phenotype-consistent extension of Physics-Informed Neural Operators (PINO) for cardiac EP simulation. It extends the [CardiacEP-PINOS](CardiacEP-PINOS/) baseline with phenotype-level supervision terms.

---

## Key Idea

Standard FNO/PINO training optimises:
- **Field fidelity**: trajectory MSE / L2
- **PDE consistency**: Aliev–Panfilov residual

PhenoPINO additionally enforces:
- **Activation time map** (L_act) — where the wavefront arrives
- **Repolarization time map** (L_rep) — where and when repolarization occurs
- **Conduction velocity regularization** (L_cv) — spatial TV on conduction structure
- **Wavefront area dynamics** (L_dyn) — temporal evolution of excited domain fraction

---

## Repository Structure

```
pheno-cardiac-operator/
├── CardiacEP-PINOS/                    # base repo (FNO/PINO for cardiac EP)
├── src/
│   ├── phenotypes.py                   # differentiable phenotype extractors
│   ├── phenotype_loss.py               # L_act, L_rep, L_cv, L_dyn + curriculum
│   ├── compat.py                       # neuralop version compatibility patch
│   ├── eval/
│   │   ├── metrics_phenotype.py        # hard phenotype metrics (eval only)
│   │   └── rollout_phenotype.py        # rollout evaluation pipeline
│   └── utils/
│       └── sparse_masking.py           # sparse supervision masking
├── scripts/
│   ├── simulate_ap.py                  # AP model numerical simulator (4 scenarios)
│   ├── build_phenotype_labels.py       # offline phenotype label builder
│   ├── train_phenopino.py              # PhenoPINO 3-stage training
│   ├── eval_phenopino.py               # rollout + phenotype evaluation
│   ├── collect_results.py              # aggregate results into paper tables
│   ├── make_figures.py                 # generate paper figures
│   └── run_experiments.sh             # experiment runner (steps 0-8)
├── configs/
│   ├── phenopino_default.yaml          # default hyperparameters
│   └── ablations/                      # ablation variant configs
├── datasets_2/                         # processed train/test splits
├── data/
│   ├── raw/                            # raw simulation tensors
│   └── processed/phenotype_labels/    # offline phenotype labels
└── outputs/
    ├── checkpoints/                    # model checkpoints
    ├── logs/                           # training logs
    ├── metrics/                        # collected results
    └── figures/                        # paper figures
```

---

## Setup

**Python environment**: use the `lscrc` conda environment.

```bash
conda activate lscrc
# neuraloperator already installed in lscrc
```

**Install remaining dependencies** (if needed):
```bash
conda run -n lscrc pip install scikit-learn pyyaml pandas
```

---

## Quick Start

### Step 0: Generate simulation data

```bash
# Generates 200-frame AP simulations for 4 scenarios (planar/centrifugal/spiral/chaotic)
python scripts/simulate_ap.py \
    --scenario planar centrifugal spiral chaotic \
    --grid 101 --frames 200 --dt_save_ms 5.0 --bcl_ms 300.0

# Build train/test splits (uses data_constructor_openCARP.py from base repo)
python CardiacEP-PINOS/Data/data_constructor_openCARP.py \
    -f data/raw/planar -r 101 -tr 0.8 -tl 200 -ts 5 -iw 5 -ow 5 -ch 2
```

### Step 1: Build phenotype labels

```bash
python scripts/build_phenotype_labels.py \
    --data_dir datasets_2/openCARP_Data \
    --scenarios planar centrifugal spiral chaotic \
    --out_dir data/processed/phenotype_labels \
    --grid 101 --t_res 5.0
```

### Step 2: Run all experiments (sequential)

```bash
bash outputs/run_sequential_training.sh
```

Or step by step:

```bash
bash scripts/run_experiments.sh 2   # FNO baselines
bash scripts/run_experiments.sh 3   # PINO baselines
bash scripts/run_experiments.sh 4   # PhenoPINO
bash scripts/run_experiments.sh 5   # Evaluate all
bash scripts/run_experiments.sh 6   # Ablation study
bash scripts/run_experiments.sh 7   # Sparse supervision
```

### Step 3: Collect results and figures

```bash
python scripts/collect_results.py --out_dir outputs/metrics
python scripts/make_figures.py --out_dir outputs/figures
```

---

## Training Details

Three-stage training:

| Stage | Epochs | Loss |
|-------|--------|------|
| Stage I | 100 | L_traj only |
| Stage II | 100 | L_traj + λ_pde·L_pde + λ_bc·L_bc + λ_ic·L_ic |
| Stage III | 200 | All + λ_phen(e)·L_phen (curriculum warm-up) |

**Curriculum warm-up**: λ_phen ramps from 0 to 0.1 over 100 epochs of Stage III.

**Loss hyperparameters** (configs/phenopino_default.yaml):
```yaml
loss:
  lambda_traj: 1.0
  lambda_pde: 0.01
  lambda_phen_max: 0.1
  warmup_epochs: 100
phenotype:
  alpha_act: 1.0
  alpha_rep: 1.0
  alpha_cv: 0.2
  alpha_dyn: 0.5
```

---

## Paper Experiments

| Table | Experiment | Script |
|-------|-----------|--------|
| Table 1 | Main comparison (FNO vs PINO vs PhenoPINO) | `run_experiments.sh 2-5` |
| Table 2 | Sparse supervision (100%→10%) | `run_experiments.sh 7` |
| Table 3 | OOD transfer (cross-scenario) | `run_experiments.sh 8` |
| Table 4 | Ablation (per loss term) | `run_experiments.sh 6` |
| Table 5 | Resolution transfer | Manual (see plan) |

---

## Citation

If you use this code, please cite both the base paper and this work:

```bibtex
@article{cardiacep_pinos,
  title={Physics-Informed Neural Operators for Cardiac Electrophysiology},
  ...
}

@article{phenopino,
  title={Beyond PDE Fidelity: Phenotype-Consistent Neural Operators for Cardiac Electrophysiology},
  ...
}
```
