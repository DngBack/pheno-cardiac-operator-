Title tạm ổn nhất
Beyond PDE Fidelity: Phenotype-Consistent Neural Operators for Cardiac Electrophysiology
Thesis
PINO/FNO hiện tại tối ưu tốt field-level fidelity và PDE residual, nhưng với cardiac EP, chỉ đúng ở mức nghiệm trường V,WV,WV,W vẫn chưa đủ. Ta muốn mô hình còn phải đúng ở mức electrophysiological phenotype suy ra từ nghiệm, như:
activation timing
repolarization timing / APD surrogate
conduction structure
pacing-conditioned temporal behavior
Vì dữ liệu paper gốc là simulation full-state, hướng đúng nhất hiện tại là phenotype-consistent operator learning, chưa cần claim clinical.

2. Full Method section theo style paper
Dưới đây là bản bạn có thể gần như bê vào draft.
2.1 Problem setup
We consider a family of cardiac electrophysiology trajectories governed by a reaction-diffusion system over a spatial domain Ω⊂R2\Omega \subset \mathbb{R}^2Ω⊂R2 and time interval [0,T][0,T][0,T]. Let
u(x,t)=[V(x,t),W(x,t)]∈R2u(x,t) = [V(x,t), W(x,t)] \in \mathbb{R}^2u(x,t)=[V(x,t),W(x,t)]∈R2
denote the state at location x∈Ωx \in \Omegax∈Ω and time ttt, where VVV is the transmembrane voltage and WWW is the recovery variable. Following the base paper, the dynamics are generated from the Aliev–Panfilov model under isotropic monodomain propagation.
Given an input context trajectory
a=u0:k:=(u(t0),u(t1),…,u(tk)),a = u_{0:k} := (u(t_0), u(t_1), \dots, u(t_k)),a=u0:k​:=(u(t0​),u(t1​),…,u(tk​)),
our goal is to learn an operator
Gθ:a↦u^k+1:k+h\mathcal{G}_\theta: a \mapsto \hat{u}_{k+1:k+h}Gθ​:a↦u^k+1:k+h​
that predicts the future trajectory over a horizon hhh.
In contrast to prior physics-informed operator learning, we seek predictions that are not only accurate in the state space and consistent with the governing PDE, but also consistent with electrophysiological phenotypes extracted from the predicted voltage dynamics.

2.2 Operator backbone
We parameterize Gθ\mathcal{G}_\thetaGθ​ using a Fourier neural operator backbone. Concretely, the model takes as input a short trajectory tensor of shape
a∈RC×L×H×W,a \in \mathbb{R}^{C \times L \times H \times W},a∈RC×L×H×W,
where C=2C=2C=2 corresponds to the voltage and recovery channels, LLL is the context length, and H×WH \times WH×W is the spatial grid resolution. This mirrors the data representation in the base paper, which batches trajectories as [B,D,L,Hgrid,Wgrid][B,D,L,H_{grid},W_{grid}][B,D,L,Hgrid​,Wgrid​].
The operator consists of:
a positional grid embedding,
a lifting layer into a higher-dimensional latent space,
MMM stacked FNO blocks,
a projection head back to the state domain.
Each FNO block applies a Fourier convolution in the spatial domain together with local channel mixing:
z(ℓ+1)=σ(W(ℓ)z(ℓ)+F−1(R(ℓ)⋅F(z(ℓ)))+b(ℓ)),z^{(\ell+1)} = \sigma \Big( W^{(\ell)} z^{(\ell)} + \mathcal{F}^{-1}\big(R^{(\ell)} \cdot \mathcal{F}(z^{(\ell)})\big) + b^{(\ell)} \Big),z(ℓ+1)=σ(W(ℓ)z(ℓ)+F−1(R(ℓ)⋅F(z(ℓ)))+b(ℓ)),
where z(ℓ)z^{(\ell)}z(ℓ) is the latent representation at layer ℓ\ellℓ, W(ℓ)W^{(\ell)}W(ℓ) is a pointwise linear map, R(ℓ)R^{(\ell)}R(ℓ) are learned spectral weights, and F\mathcal{F}F denotes the Fourier transform. This follows the same design principle as the FNO backbone used in the base paper.
We use the multi-frame setting as the default training mode, since the base paper shows that multi-frame training substantially improves sequential rollout performance over single-frame training.

2.3 Physics-informed trajectory prediction
The base state prediction loss is
Ltraj(θ)=1N∑i=1N∥u^k+1:k+h(i)−uk+1:k+h(i)∥22.L_{\text{traj}}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \left\| \hat{u}^{(i)}_{k+1:k+h} - u^{(i)}_{k+1:k+h} \right\|_2^2.Ltraj​(θ)=N1​i=1∑N​​u^k+1:k+h(i)​−uk+1:k+h(i)​​22​.
To preserve consistency with the governing dynamics, we also include a PDE residual loss. Let the Aliev–Panfilov residuals for the voltage and recovery equations be denoted by rV(u^)r_V(\hat{u})rV​(u^) and rW(u^)r_W(\hat{u})rW​(u^). Then
Lpde(θ)=1∣Ω∣∣T∣∑x∈Ω,t∈T(λV rV(x,t;u^)2+λW rW(x,t;u^)2),L_{\text{pde}}(\theta) = \frac{1}{|\Omega||\mathcal{T}|} \sum_{x \in \Omega, t \in \mathcal{T}} \left( \lambda_V \, r_V(x,t;\hat{u})^2 + \lambda_W \, r_W(x,t;\hat{u})^2 \right),Lpde​(θ)=∣Ω∣∣T∣1​x∈Ω,t∈T∑​(λV​rV​(x,t;u^)2+λW​rW​(x,t;u^)2),
where T\mathcal{T}T is the set of predicted time steps. As in the base paper, temporal derivatives can be approximated using finite differences over the predicted multi-frame trajectory, which is one reason multi-frame supervision is especially natural for PINO-style training.
We optionally include boundary and initial consistency terms:
Lbc,Lic.L_{\text{bc}}, \qquad L_{\text{ic}}.Lbc​,Lic​.
The standard PINO objective is then
Lbase=Ltraj+λpdeLpde+λbcLbc+λicLic.L_{\text{base}} = L_{\text{traj}} + \lambda_{\text{pde}} L_{\text{pde}} + \lambda_{\text{bc}} L_{\text{bc}} + \lambda_{\text{ic}} L_{\text{ic}}.Lbase​=Ltraj​+λpde​Lpde​+λbc​Lbc​+λic​Lic​.
2.4 Phenotype-consistent supervision
The key idea of our method is to augment LbaseL_{\text{base}}Lbase​ with phenotype-level constraints extracted from the predicted voltage field V^(x,t)\hat{V}(x,t)V^(x,t).
2.4.1 Soft activation-time extractor
For each spatial location xxx, we define a soft activation-time estimator using the temporal upstroke:
sact(x,t)=∂tV^(x,t),s_{\text{act}}(x,t) = \partial_t \hat{V}(x,t),sact​(x,t)=∂t​V^(x,t), πact(x,t)=exp⁡(βactsact(x,t))∑t′exp⁡(βactsact(x,t′)),\pi_{\text{act}}(x,t) = \frac{\exp(\beta_{\text{act}} s_{\text{act}}(x,t))} {\sum_{t'} \exp(\beta_{\text{act}} s_{\text{act}}(x,t'))},πact​(x,t)=∑t′​exp(βact​sact​(x,t′))exp(βact​sact​(x,t))​, T^act(x)=∑t∈Tt πact(x,t).\hat{T}_{\text{act}}(x) = \sum_{t \in \mathcal{T}} t \, \pi_{\text{act}}(x,t).T^act​(x)=t∈T∑​tπact​(x,t).
Given simulator-derived activation labels Tact∗(x)T_{\text{act}}^*(x)Tact∗​(x), we define
Lact=1∣Ω∣∑x∈Ω∣T^act(x)−Tact∗(x)∣.L_{\text{act}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \left| \hat{T}_{\text{act}}(x)-T_{\text{act}}^*(x) \right|.Lact​=∣Ω∣1​x∈Ω∑​​T^act​(x)−Tact∗​(x)​.
2.4.2 Soft repolarization-time and APD surrogate
We similarly define a soft repolarization-time estimator using a soft threshold-crossing rule on the falling phase of the action potential. Let T^rep(x)\hat{T}_{\text{rep}}(x)T^rep​(x) be the soft repolarization time. Then the action-potential duration surrogate is
APD^(x)=T^rep(x)−T^act(x).\widehat{\text{APD}}(x) = \hat{T}_{\text{rep}}(x)-\hat{T}_{\text{act}}(x).APD(x)=T^rep​(x)−T^act​(x).
We define
Lrep=1∣Ω∣∑x∈Ω∣T^rep(x)−Trep∗(x)∣,L_{\text{rep}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \left| \hat{T}_{\text{rep}}(x)-T_{\text{rep}}^*(x) \right|,Lrep​=∣Ω∣1​x∈Ω∑​​T^rep​(x)−Trep∗​(x)​,
and optionally
Lapd=1∣Ω∣∑x∈Ω∣APD^(x)−APD∗(x)∣.L_{\text{apd}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \left| \widehat{\text{APD}}(x)-\text{APD}^*(x) \right|.Lapd​=∣Ω∣1​x∈Ω∑​​APD(x)−APD∗(x)​.
2.4.3 Conduction-structure regularization
From the activation map, we define a conduction surrogate
CV^(x)=1∥∇T^act(x)∥+ε.\widehat{CV}(x) = \frac{1}{\|\nabla \hat{T}_{\text{act}}(x)\| + \varepsilon}.CV(x)=∥∇T^act​(x)∥+ε1​.
If simulator-derived conduction labels are available, we use
Lcv=1∣Ω∣∑x∈Ω∣CV^(x)−CV∗(x)∣.L_{\text{cv}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \left| \widehat{CV}(x)-CV^*(x) \right|.Lcv​=∣Ω∣1​x∈Ω∑​​CV(x)−CV∗(x)​.
If full conduction labels are not available, we instead use a weakly supervised structural term that penalizes implausible conduction discontinuities:
Lcv-struct=1∣Ω∣∑x∈Ω∥∇CV^(x)∥1.L_{\text{cv-struct}} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \|\nabla \widehat{CV}(x)\|_1.Lcv-struct​=∣Ω∣1​x∈Ω∑​∥∇CV(x)∥1​.
2.4.4 Pacing-conditioned temporal consistency
To capture phenotype behavior across pacing conditions or scenario variants, we introduce a trajectory-level summary functional Φ(V^)\Phi(\hat{V})Φ(V^) and enforce agreement with reference physiology summaries:
Ldyn=∥Φ(V^)−Φ(V∗)∥22.L_{\text{dyn}} = \left\| \Phi(\hat{V}) - \Phi(V^*) \right\|_2^2.Ldyn​=​Φ(V^)−Φ(V∗)​22​.
Depending on the experiment, Φ\PhiΦ may encode:
activation histogram statistics,
repolarization dispersion,
wavefront area over time,
trajectory-level temporal frequency summaries.
This term is intentionally broader than restitution, because your current base data is not yet a full pacing-protocol dataset.

2.5 Full objective
Our final loss is
Lfull=Ltraj+λpdeLpde+λbcLbc+λicLic+λphenLphen,L_{\text{full}} = L_{\text{traj}} + \lambda_{\text{pde}}L_{\text{pde}} + \lambda_{\text{bc}}L_{\text{bc}} + \lambda_{\text{ic}}L_{\text{ic}} + \lambda_{\text{phen}} L_{\text{phen}},Lfull​=Ltraj​+λpde​Lpde​+λbc​Lbc​+λic​Lic​+λphen​Lphen​,
where
Lphen=αactLact+αrepLrep+αcvLcv+αdynLdyn.L_{\text{phen}} = \alpha_{\text{act}}L_{\text{act}} + \alpha_{\text{rep}}L_{\text{rep}} + \alpha_{\text{cv}}L_{\text{cv}} + \alpha_{\text{dyn}}L_{\text{dyn}}.Lphen​=αact​Lact​+αrep​Lrep​+αcv​Lcv​+αdyn​Ldyn​.
This formulation makes the contribution clean:
trajectory fidelity,
PDE fidelity,
phenotype fidelity.

2.6 Training procedure
We use a two-stage training schedule, motivated by the base paper’s finding that PINO benefits from data-first pretraining followed by physics-based fine-tuning.
Stage I: trajectory pretraining
Optimize only
Ltraj.L_{\text{traj}}.Ltraj​.
Stage II: constrained fine-tuning
Optimize
Lfull.L_{\text{full}}.Lfull​.
Optional curriculum
For stability, we gradually increase phenotype weight:
λphen(e)=λphenmax⁡⋅min⁡(1,eEwarm),\lambda_{\text{phen}}(e) = \lambda_{\text{phen}}^{\max} \cdot \min\left(1, \frac{e}{E_{\text{warm}}}\right),λphen​(e)=λphenmax​⋅min(1,Ewarm​e​),
where eee is the epoch index and EwarmE_{\text{warm}}Ewarm​ is the warm-up period.
This avoids forcing brittle phenotype supervision too early, before the model learns a reasonable voltage manifold.

2.7 Algorithm box
Algorithm 1: Phenotype-Consistent PINO
Input: training trajectories {u0:T(i)}i=1N\{u^{(i)}_{0:T}\}_{i=1}^N{u0:T(i)​}i=1N​, PDE parameters, phenotype extractors Ψ\PsiΨ
 Output: operator parameters θ\thetaθ
Construct multi-frame training pairs (a(i),utarget(i))(a^{(i)}, u^{(i)}_{\text{target}})(a(i),utarget(i)​).
Stage I: optimize θ\thetaθ on LtrajL_{\text{traj}}Ltraj​.
For each mini-batch in Stage II:
predict future trajectory u^=Gθ(a)\hat{u} = \mathcal{G}_\theta(a)u^=Gθ​(a),
compute LtrajL_{\text{traj}}Ltraj​,
compute PDE residual loss LpdeL_{\text{pde}}Lpde​,
extract phenotype summaries Ψ(V^)\Psi(\hat{V})Ψ(V^),
compute phenotype losses LphenL_{\text{phen}}Lphen​,
update θ\thetaθ using LfullL_{\text{full}}Lfull​.
Evaluate under both point-to-point and rollout settings.

3. Repo architecture ở mức triển khai
Tôi khuyên repo phải chia thành 6 tầng rõ ràng. NeurIPS rất coi trọng reproducibility, nên repo cần khiến người khác nhìn vào là hiểu pipeline ngay.
3.1 Cây thư mục
cardiac_phenopino/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── data/
│   │   ├── opencarp_base.yaml
│   │   ├── opencarp_multiframe.yaml
│   │   └── opencarp_resolution_transfer.yaml
│   ├── model/
│   │   ├── fno_base.yaml
│   │   ├── pino_base.yaml
│   │   └── phenopino.yaml
│   ├── train/
│   │   ├── stage1_pretrain.yaml
│   │   ├── stage2_pino.yaml
│   │   └── stage2_phenopino.yaml
│   └── exp/
│       ├── planar.yaml
│       ├── centrifugal.yaml
│       ├── spiral.yaml
│       ├── spiral_break.yaml
│       └── cross_scenario.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── cache/
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   ├── windows.py
│   │   ├── phenotypes.py
│   │   └── split.py
│   ├── models/
│   │   ├── layers/
│   │   │   ├── spectral_conv.py
│   │   │   ├── fno_block.py
│   │   │   └── mlp_gate.py
│   │   ├── fno.py
│   │   ├── pino.py
│   │   └── phenopino.py
│   ├── physics/
│   │   ├── aliev_panfilov.py
│   │   ├── residuals.py
│   │   ├── finite_diff.py
│   │   └── boundary.py
│   ├── losses/
│   │   ├── trajectory.py
│   │   ├── pde.py
│   │   ├── phenotype.py
│   │   ├── weighting.py
│   │   └── total.py
│   ├── trainers/
│   │   ├── base_trainer.py
│   │   ├── stage1_trainer.py
│   │   ├── stage2_pino_trainer.py
│   │   └── stage2_phenopino_trainer.py
│   ├── eval/
│   │   ├── rollout.py
│   │   ├── metrics_field.py
│   │   ├── metrics_phenotype.py
│   │   ├── resolution_transfer.py
│   │   └── visualization.py
│   ├── utils/
│   │   ├── seed.py
│   │   ├── logging.py
│   │   ├── checkpoint.py
│   │   └── registry.py
│   └── main.py
├── scripts/
│   ├── preprocess_opencarp.py
│   ├── build_phenotype_labels.py
│   ├── train_stage1.sh
│   ├── train_stage2_pino.sh
│   ├── train_stage2_phenopino.sh
│   ├── eval_rollout.sh
│   ├── eval_resolution_transfer.sh
│   └── make_figures.sh
├── notebooks/
│   ├── sanity_checks.ipynb
│   └── figure_debug.ipynb
└── outputs/
   ├── checkpoints/
   ├── logs/
   ├── metrics/
   └── figures/

3.2 File nào viết trước
Phase A — data and physics
src/data/dataset.py
src/data/windows.py
src/physics/aliev_panfilov.py
src/physics/finite_diff.py
src/physics/residuals.py
Mục tiêu: đọc data, tạo cặp multi-frame, tính residual được.
Phase B — backbone
src/models/layers/spectral_conv.py
src/models/layers/fno_block.py
src/models/fno.py
src/models/pino.py
Mục tiêu: reproduce baseline FNO/PINO trước.
Phase C — phenotype branch
src/data/phenotypes.py
src/losses/phenotype.py
src/models/phenopino.py
Mục tiêu: thêm phenotype extractors và loss.
Phase D — training and eval
src/trainers/stage1_trainer.py
src/trainers/stage2_pino_trainer.py
src/trainers/stage2_phenopino_trainer.py
src/eval/metrics_field.py
src/eval/metrics_phenotype.py
src/eval/rollout.py

3.3 Input / output từng module
dataset.py
Input: đường dẫn tới tensor trajectories
 Output: sample dict
{
 "input": Tensor[C, L_in, H, W],
 "target": Tensor[C, L_out, H, W],
 "meta": {
     "scenario": str,
     "t_start": int,
     "resolution": int
 }
}
phenotypes.py
Input: voltage trajectory V[L,H,W]
 Output: phenotype dict
{
 "activation_map": Tensor[H,W],
 "repolarization_map": Tensor[H,W],
 "apd_map": Tensor[H,W],
 "wavefront_area_curve": Tensor[L]
}
residuals.py
Input: predicted state u_hat[B,C,L,H,W]
 Output: scalar residual terms
{
 "res_v": Tensor[],
 "res_w": Tensor[]
}
phenotype.py
Input: predicted/target phenotype dicts
 Output: scalar losses
{
 "loss_act": Tensor[],
 "loss_rep": Tensor[],
 "loss_cv": Tensor[],
 "loss_dyn": Tensor[]
}
rollout.py
Input: model, seed context, rollout horizon
 Output: full predicted trajectory + metrics

3.4 Class design
Models
class SpectralConv2d(nn.Module): ...
class FNOBlock(nn.Module): ...
class FNOBackbone(nn.Module): ...
class PINOModel(nn.Module): ...
class PhenoPINOModel(nn.Module): ...
Physics
class AlievPanfilovParams:
   D: float
   a: float
   mu1: float
   mu2: float
   k: float
   eps: float
Trainers
class BaseTrainer: ...
class Stage1Trainer(BaseTrainer): ...
class Stage2PINOTrainer(BaseTrainer): ...
class Stage2PhenoPINOTrainer(BaseTrainer): ...
Losses
class TrajectoryLoss(nn.Module): ...
class PDEResidualLoss(nn.Module): ...
class PhenotypeLoss(nn.Module): ...
class TotalLoss(nn.Module): ...

3.5 Config YAML nên có gì
configs/model/phenopino.yaml
model:
 name: phenopino
 in_channels: 2
 out_channels: 2
 hidden_channels: 64
 num_fno_blocks: 4
 fourier_modes_x: 16
 fourier_modes_y: 16
 context_len: 5
 pred_len: 5
 use_grid_embedding: true
 use_skip: true
 dropout: 0.0
configs/train/stage2_phenopino.yaml
train:
 epochs: 1000
 batch_size: 4
 optimizer: adam
 lr: 5e-4
 scheduler: cosine
 grad_clip: 1.0
 seed: 42

loss:
 lambda_traj: 1.0
 lambda_pde: 0.1
 lambda_bc: 0.01
 lambda_ic: 0.01
 lambda_phen: 0.1

phenotype:
 alpha_act: 1.0
 alpha_rep: 1.0
 alpha_cv: 0.2
 alpha_dyn: 0.5
 beta_act: 20.0
 beta_rep: 20.0
 warmup_epochs: 100
configs/data/opencarp_multiframe.yaml
data:
 root: data/processed
 scenarios: [planar, centrifugal, spiral, spiral_break]
 train_split: train
 val_split: val
 test_split: test
 context_len: 5
 pred_len: 5
 stride: 1
 normalize_voltage: true
 normalize_recovery: true
 resolution: 401

3.6 End-to-end scripts
Preprocess
python scripts/preprocess_opencarp.py \
 --raw_dir data/raw \
 --out_dir data/processed
Build phenotype labels
python scripts/build_phenotype_labels.py \
 --data_dir data/processed \
 --out_dir data/processed/phenotypes
Stage 1
python -m src.main train \
 --config configs/train/stage1_pretrain.yaml \
 --model configs/model/fno_base.yaml \
 --data configs/data/opencarp_multiframe.yaml
Stage 2 baseline PINO
python -m src.main train \
 --config configs/train/stage2_pino.yaml \
 --model configs/model/pino_base.yaml \
 --data configs/data/opencarp_multiframe.yaml \
 --resume outputs/checkpoints/stage1.ckpt
Stage 2 PhenoPINO
python -m src.main train \
 --config configs/train/stage2_phenopino.yaml \
 --model configs/model/phenopino.yaml \
 --data configs/data/opencarp_multiframe.yaml \
 --resume outputs/checkpoints/stage1.ckpt
Evaluation
python -m src.main eval_rollout \
 --ckpt outputs/checkpoints/phenopino.ckpt \
 --data configs/data/opencarp_multiframe.yaml

4. Experimental table plan chuẩn NeurIPS
Vì main text của NeurIPS ngắn, bảng và hình phải rất có chiến lược. Main text hiện giới hạn 9 trang nội dung, appendix không giới hạn, nên bạn phải để bảng “load-bearing” vào main paper, còn sensitivity phụ cho appendix.
4.1 Bảng 1 — Main comparison
Mục tiêu: chốt claim chính.
Model
P2P RMSE ↓
Rollout RMSE ↓
Act. MAE ↓
Rep. MAE ↓
Wavefront Dyn. Err ↓
FNO










PINO










PINO + naive aux










PhenoPINO (ours)











Ghi chú
report theo từng scenario ở appendix
main paper report averaged + per-scenario best/median

4.2 Bảng 2 — Sparse supervision / reduced labels
Mục tiêu: chứng minh phenotype loss có ích nhất khi label field bị hạn chế.
Supervision ratio
PINO Rollout ↓
Ours Rollout ↓
PINO Act. MAE ↓
Ours Act. MAE ↓
100%








50%








25%








10%









Cách làm
random spatial masking
random temporal masking
hoặc chỉ giám sát voltage channel, recovery latent

4.3 Bảng 3 — Cross-scenario / OOD transfer
Mục tiêu: chứng minh phenotype constraints giúp generalization.
Train scenarios
Test scenario
PINO Rollout ↓
Ours Rollout ↓
PINO Act. MAE ↓
Ours Act. MAE ↓
planar + centrifugal
spiral








planar + spiral
spiral-break








all but one
held-out










4.4 Bảng 4 — Ablation of loss terms
Variant
Rollout ↓
Act. MAE ↓
Rep. MAE ↓
PINO






+ LactL_{\text{act}}Lact​






+ Lact+LrepL_{\text{act}} + L_{\text{rep}}Lact​+Lrep​






+ Lact+Lrep+LdynL_{\text{act}} + L_{\text{rep}} + L_{\text{dyn}}Lact​+Lrep​+Ldyn​






full








4.5 Bảng 5 — Resolution transfer
Paper gốc cho thấy neural operators giữ được chất lượng khi upscale resolution, nên bạn phải giữ benchmark này để không đánh mất operator advantage.
Train resolution
Test resolution
PINO RMSE ↓
Ours RMSE ↓
PINO Act. MAE ↓
Ours Act. MAE ↓
1x
1.25x








1x
2.5x








1x
5x








1x
10x










5. Figure plan chuẩn NeurIPS
Figure 1 — Method overview
Một sơ đồ 3 khối:
context trajectory → FNO/PINO operator → predicted future trajectory
rồi từ trajectory predicted tách ra 2 nhánh:
PDE residual branch
phenotype extraction branch
Mục tiêu: reviewer nhìn 10 giây là hiểu contribution.

Figure 2 — Qualitative rollout comparison
4 cột:
GT
FNO
PINO
Ours
4 hàng:
planar
centrifugal
spiral
spiral-breakup
Hiển thị frame tại 3 thời điểm rollout xa.
Mục tiêu: cho thấy failure mode của baseline.

Figure 3 — Activation / repolarization maps
Mỗi scenario:
GT activation map
PINO activation map
Ours activation map
absolute error heatmap
Làm tương tự cho repolarization.
Mục tiêu: chứng minh “RMSE gần nhau nhưng phenotype khác nhau”.

Figure 4 — Long-horizon error accumulation
Plot theo rollout step:
field RMSE
activation error
repolarization error
đường cho FNO / PINO / Ours.
Mục tiêu: claim về stability.

Figure 5 — Sparse supervision robustness
X-axis: supervision ratio
 Y-axis: rollout error / activation MAE
Mục tiêu: Ours xuống chậm hơn baseline.

Figure 6 — Resolution transfer
X-axis: test resolution scale
 Y-axis: RMSE và activation MAE
Mục tiêu: phenotype-aware training không làm mất tính resolution-transfer.

6. Thứ tự chạy thực nghiệm
Bước 1 — Reproduce base paper
Phải có:
FNO
PINO
single-frame / multi-frame
P2P / rollout
Lý do: paper gốc cho thấy multi-frame rollout tốt hơn, đây là baseline logic của toàn paper bạn.
Bước 2 — Chốt default setup
Tôi khuyên:
multi-frame
pred_len = 5
4 scenarios riêng + mixed-scenario
stage1 pretrain, stage2 constrained fine-tune
Bước 3 — Thêm phenotype labels offline
Từ ground-truth voltage trajectories:
build activation maps
build repolarization maps
build APD surrogate
build wavefront-area curves
Làm offline để train ổn định hơn.
Bước 4 — Chạy ablation loss
act
act+rep
act+rep+dyn
full
Bước 5 — Chạy sparse/OOD/resolution
Đây là 3 block giúp paper vượt qua mức “just another regularizer”.

7. Storyline cho paper
Introduction
Neural operators/PINO đã cho thấy hứa hẹn trong cardiac EP surrogate modeling.
Nhưng current training objective chủ yếu tối ưu trajectory + PDE consistency.
Trong cardiac EP, field-level correctness chưa đảm bảo phenotype-level correctness.
Chúng tôi đề xuất phenotype-consistent operator learning.
Kết quả: tốt hơn về rollout, activation, repolarization, sparse supervision, OOD.
Contributions
Đề xuất một objective mới cho cardiac neural operators với phenotype-level supervision.
Thiết kế differentiable phenotype extractors từ predicted voltage dynamics.
Chứng minh cải thiện trên long-horizon rollout, phenotype fidelity, và robustness.
Cung cấp pipeline tái lập được theo đúng tinh thần reproducibility.

8. Phần nào viết trước, phần nào code trước
Viết trước
Method skeleton
Experiment matrix
Metric definitions
Code trước
data loader + windows
baseline FNO/PINO
rollout evaluator
phenotype label builder
phenotype losses
ablations
Lý do: nếu chưa reproduce baseline, thêm method mới sẽ rất dễ mơ hồ.

9. Phiên bản tối thiểu nên chạy đầu tiên
Để không ôm quá nhiều, tôi khuyên MVP như sau:
Model
multi-frame PINO backbone
New losses
LactL_{\text{act}}Lact​
LrepL_{\text{rep}}Lrep​
LdynL_{\text{dyn}}Ldyn​
Metrics
rollout RMSE
activation MAE
repolarization MAE
Experiments
4 scenarios
1 sparse supervision experiment
1 cross-scenario experiment
Chỉ cần block này đã đủ thành một draft rất mạnh.

10. Chốt chiến lược
Nếu bạn triển khai đúng hướng trên, paper của bạn sẽ không còn là:
“PINO + thêm một chút regularization”
mà sẽ thành:
“A neural operator that is constrained at three levels: trajectory, PDE, and electrophysiological phenotype.”

