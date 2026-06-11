# Thermodynamically consistent PIDL constitutive model — repaired & optimized

Codebase accompanying **Bahtiri, Arash, Scheffler, Jux, Rolfes**,
*A thermodynamically consistent physics-informed deep learning material model
for short fiber/polymer nanocomposites*, CMAME 427 (2024) 117038
([doi:10.1016/j.cma.2024.117038](https://doi.org/10.1016/j.cma.2024.117038)).

# Choose a model

This repository **intentionally ships two primary selectable constitutive
models** (plus one optional strict-thermodynamic model). You choose
explicitly — in Python, on the command line, and in the saved artifacts:

| Choice | Use this when | Architecture | Reference MAE | Key limitation |
|---|---|---|---:|---|
| `paper_faithful` | reproducing the repaired paper architecture or comparing against the initial PIDL design | LSTM PIDL | 5.73 MPa | less accurate and timestep-sensitive |
| `optimized_expint` | seeking the best predictive accuracy and stable timestep re-discretization | exponential-integrator PIDL | 3.14 MPa | thermodynamic consistency enforced softly |
| `strict_gsm` (optional) | requiring D ≥ 0 by construction | conditional GSM | 8.96 MPa | lower predictive accuracy; rollout-only |

```text
Default recommendation: optimized_expint
```

```python
from pidl.inference import ConstitutiveSurrogate

# recommended default (best accuracy, discretization-invariant)
surrogate = ConstitutiveSurrogate.from_pretrained(
    model_name="optimized_expint"
)

# explicit selection of the repaired paper-oriented baseline
surrogate = ConstitutiveSurrogate.from_pretrained(
    model_name="paper_faithful"
)
```

```bash
python scripts/predict.py --list-models
python scripts/predict.py --model optimized_expint \
    --input examples/example_history.csv --output predictions.csv
python scripts/run_release_smoke_test.py     # verify the whole release
```

Full decision guide: [docs/model_selection_guide.md](docs/model_selection_guide.md).
Model cards: [paper_faithful](docs/paper_faithful_model_card.md) ·
[optimized_expint](docs/optimized_expint_model_card.md) ·
[strict_gsm](docs/strict_gsm_model_card.md).
Release artifacts + hashes: `artifacts/release/`
([docs/artifact_manifest.md](docs/artifact_manifest.md)).

**Legacy note:** the originally published scripts (`Main_ML.py`,
`DL_model.py`, `misc.py`) are preserved **untouched in the isolated
[`legacy/`](legacy/) folder for historical traceability only** — they do not
run (see [docs/paper_to_code_mapping.md](docs/paper_to_code_mapping.md)) and
are not reachable from the production inference API. `paper_faithful` is the
repaired, executable equivalent of that initial architecture;
`optimized_expint` is the recommended accuracy-focused model.

---

`main` carries the curated scientific release (v1.0.0). Development
history lives on the branches:
- **`repaired`**: full audit + repair of the published implementation
  (defect list: [docs/paper_to_code_mapping.md](docs/paper_to_code_mapping.md));
- **`mae-optimization`**: staged accuracy optimization — protocol in
  [docs/optimization_protocol.md](docs/optimization_protocol.md), campaign
  report in [reports/final_accuracy_optimization.md](reports/final_accuracy_optimization.md);
- **`dual-model-release`**: release packaging incl. dev-only tooling
  ([reports/final_dual_model_release.md](reports/final_dual_model_release.md)).

The original README: `git show ffc9cd5:README.md`.

## Best model: C3 "expint dt-free"

**3.14 ± 0.07 MPa** condition-balanced validation MAE (10 unseen curves,
3 from-scratch seeds; 3-seed ensemble 2.81 MPa), mean R² 0.85, worst
condition 6.46 MPa — vs 4.11 ± 0.43 for the tuned LSTM baseline (−24 %) and
5.73 for the repaired paper-faithful model. **Discretization-invariant:**
3.04 / 3.09 / 3.03 MPa when the same curves are sampled at 1000 / 500 / 2000
steps (the LSTM degrades to 12–14 MPa). Deployable artifact:
`artifacts/release/optimized_expint/`; config: `configs/expint_best.yaml` +
`model.drop_dt_feature=true`; model card:
[reports/final_model_card.md](reports/final_model_card.md).

Architecture (Config A — no stress inputs anywhere):

```
inputs (per step):  C = λ² (log strain), v_np, w, 1/T-Kelvin embedding; Δt structural
latent dynamics:    2 × ExpIntCell(40)   s⁺ = s + (1 − e^(−Δt/τ))(g − s)
                    g = tanh head, τ ∈ [0.05, 5000] s learned relaxation
                    spectrum (neural generalized-Maxwell ladder); initial
                    state learned from (v_np, w, 1/T)
internal variables: z ∈ R⁸ = Dense(2×30 swish)(s), L2-regularized
free energy:        PICNN(2×48), convex in C̃, input [C̃; z],
                    anchored ψ̂ = ψ(C̃,z) − ψ(C̃_ref,z)  ⇒  ψ(C=I) ≡ 0 exact
outputs (via AD):   S = 2(s_ψ/s_C) ∂ψ̂/∂C̃,  σ = λ²S (Cauchy)
                    D = −s_ψ Σ_α ∂ψ̂/∂z_α ż_α  [MPa/s], penalty β=10
loss:               MAE × (1.5 on unloading) × (1 + 0.5·t/T cycle ramp)
size:               22 242 parameters, 273 kB checkpoint
```

The exponential-integrator update is the exact one-step solution of the
relaxation ODE ṡ = (g − s)/τ with g, τ frozen over the step: Δt enters the
dynamics structurally, the update is a convex combination (unconditionally
stable), and the trajectory converges to the underlying ODE as Δt → 0 —
which is why re-discretization does not move the predictions.

For guaranteed D ≥ 0 use the strict-thermodynamic GSM instead
(`artifacts/release/strict_gsm`, 8.96 MPa, zero violations by construction).

## What was wrong, in one paragraph

The published scripts do not run (constructor/`setTraining` keyword
mismatches, missing imports); temperature is parsed but never fed to any
network; the stress is obtained by differentiating a *normalized* energy
w.r.t. a *normalized* strain feature and un-normalizing with an affine offset
that breaks σ(C=I)=0; the dissipation is scaled by an ad-hoc heuristic; the
physical per-step Δt is collapsed to a scalar mean; the paper's adaptive
physics-weighting (Eqs. 31–32) is absent; and cubic resampling could corrupt
the time axis. All items, with severities, fixes and the tests that pin them
down: [docs/paper_to_code_mapping.md](docs/paper_to_code_mapping.md).

## Repository layout

```
src/pidl/                 repaired package
  scaling.py              FeatureScaler / TargetScale (train-only, serialized)
  data.py                 .mat loading, strain semantics, resampling, cycles
  models/baseline.py      RepairedPIDL (paper architecture, corrected; rnn:
                          lstm | gru | expint, temp_rep, learned_z0, ...)
  models/cells.py         ExpIntCell (discretization-stable latent dynamics)
  models/gsm.py           ConditionalGSM (hard D>=0, multi-branch)
  models/autoregressive.py Config-B challenger (closed-loop evaluated)
  models/energy.py        PICNN / MLP free-energy networks
  training.py             custom loops, adaptive beta, per-term loss logging,
                          unloading/cycle-ramp loss weights
  evaluation.py           metrics, cycle metrics, thermo diagnostics, plots
  inference.py            ConstitutiveSurrogate: stateful step/rollout API
configs/                  baseline, tuned_baseline, expint_best (winner),
                          improved_gsm, autoregressive_b, search_space
scripts/                  predict (CLI model selector), train, evaluate,
                          audit_dataset, run_smoke_test, run_release_smoke_test,
                          run_experiment_matrix, run_loco, run_hpo,
                          residual_analysis, run_accuracy_optimization,
                          run_final_evaluation, run_inference_smoke_test
tests/                    103 unit tests (scaling, chain rule, dissipation,
                          leakage, cells, inference API, registry, CLI, ...)
docs/                     paper_to_code_mapping, state_of_the_art_review,
                          implementation_decisions, optimization_protocol
reports/                  data_audit, baseline_reproduction, model_comparison,
                          final_recommendation (repair campaign);
                          reference_reproduction, residual_error_analysis,
                          optimization_*, final_accuracy_optimization,
                          final_model_card, final_* CSVs (optimization)
artifacts/                deployable checkpoints + scalers + configs:
                          C3_expint_dtfree (best), B1_tuned_s42,
                          M1_baseline_full, M2_gsm_full (strict thermo)
legacy/                   archived original scripts (byte-identical to ffc9cd5)
```

## Setup

```bash
# Python 3.10, CPU TensorFlow
pip install -r requirements.txt
```

## Exact commands

```bash
# 1. audit the dataset (writes reports/data_audit.md + plots)
python scripts/audit_dataset.py

# 2. unit tests
python -m pytest tests -q

# 3. fast end-to-end smoke test (~5 min CPU)
python scripts/run_smoke_test.py

# 4. train the repaired baseline (paper split; ~5 min CPU to early stop)
python scripts/train.py --config configs/baseline.yaml --tag baseline_full

# 5. train the improved GSM model
python scripts/train.py --config configs/improved_gsm.yaml --tag gsm_full

# 6. evaluate any run (metrics, plots, robustness suite)
python scripts/evaluate.py --run experiments/<run_dir> --robustness

# 7. full ablation matrix (writes reports/experiment_matrix.csv)
python scripts/run_experiment_matrix.py

# 8. leave-one-condition-out generalization (protocol B)
python scripts/run_loco.py

# 9. compact hyperparameter study (Optuna, inner split)
python scripts/run_hpo.py --trials 12

# 10. train the BEST model (C3) and verify it
python scripts/train.py --config configs/expint_best.yaml \
    --override model.drop_dt_feature=true --tag C3
python scripts/evaluate.py --run experiments/<run_dir> --robustness
python scripts/run_inference_smoke_test.py --run artifacts/release/optimized_expint

# 11. staged accuracy-optimization campaign (Layer-A tuning only)
python scripts/run_accuracy_optimization.py --mode reference
python scripts/run_accuracy_optimization.py --mode screen --trials 36
python scripts/run_accuracy_optimization.py --mode promote --top 4
python scripts/run_accuracy_optimization.py --mode confirm --names 17,24
python scripts/run_final_evaluation.py \
    --extra "C3_expint_dtfree=expint_best.yaml;model.drop_dt_feature=true"
```

Each training run creates a versioned directory under `experiments/`
containing `weights_best.h5`, `feature_scaler.json`, `target_scale.json`,
`config_resolved.json`, `split.json`, `history.csv` (per-term losses,
adaptive β trace), `train.log`, and after evaluation an `evaluation/` folder
with metrics JSON/CSV and all plots.

## Models

| model | file | guarantees |
|---|---|---|
| `RepairedPIDL` (Config A; LSTM/GRU/**expint** encoder) | `models/baseline.py` + `models/cells.py` | ψ(C=I)=0 exact; ψ convex in C (PICNN); σ=0 ⇔ ∂ψ/∂C=0; D≥0 via penalty; temperature consumed (tested); expint variant: discretization-stable by construction |
| `ConditionalGSM` (strict thermo) | `models/gsm.py` | all of the above **plus D≥0 by construction** (PSD gradient-flow evolution, quadratic dual dissipation potential), multi-branch eq/non-eq split |
| `AutoregressiveRNN` (Config B) | `models/autoregressive.py` | none (benchmark only); strictly closed-loop at evaluation |

The corrected scaling chain (`docs/implementation_decisions.md` D4–D6):
σ̃=σ/s_σ (multiplicative), ψ_phys=s_ψ ψ̂ with s_ψ=s_σ s_C/2,
S = 2(s_ψ/s_C) ∂ψ̂/∂C̃, σ = λ²S (Cauchy, J=1), D = −s_ψ Σ_α ∂ψ̂/∂z_α ż_α [MPa/s].

## Results

Benchmark = paper split (train 0/10 % BNP, validate 5 % + 50 °C curves),
condition-balanced MAE, 3 from-scratch seeds:

| model | MAE (MPa) | R² | worst cond. | 500/2000-step MAE | D<0 |
|---|---|---|---|---|---|
| legacy code | crashes | — | — | — | — |
| repaired paper-faithful (M1) | 5.73 | −0.12 | 20.8 | 14.5 / 9.7 | soft, tiny |
| tuned LSTM baseline (B1) | 4.11 ± 0.43 | 0.76 | 8.6 | 13.8 / 12.1 | soft, tiny |
| **C3 expint dt-free (best)** | **3.14 ± 0.07** | **0.85** | **6.5** | **3.1 / 3.0** | soft, tiny |
| C3 3-seed ensemble | 2.81 | 0.89 | 6.5 | — | soft, tiny |
| GSM (strict thermo) | 8.96 | −0.34 | 13.5 | 9.0 / 9.0 | **zero, exact** |

Details: [reports/final_accuracy_optimization.md](reports/final_accuracy_optimization.md),
[reports/final_model_card.md](reports/final_model_card.md),
[reports/model_comparison.md](reports/model_comparison.md) (repair-campaign
ablations) and [reports/final_recommendation.md](reports/final_recommendation.md).

## Inference (deployment)

```python
from pidl.inference import ConstitutiveSurrogate

s = ConstitutiveSurrogate.from_run("artifacts/release/optimized_expint")
s.initialize([{"vnp": 5.0, "w": 0.0, "theta": 23.0}])
out = s.step(strain=0.001, dt=0.1)        # stateful one-step (FE-style)
out = s.rollout(strain_seq, dt_seq, conds)  # vectorized sequences
```

Deterministic, batched, CPU-only friendly, no stress-label access by
construction; runtime: [reports/final_inference_benchmark.md](reports/final_inference_benchmark.md).

## Data

22 `.mat` files (`expStress` [MPa], `trueStrain` [log strain], `timeVec` [s]),
split per the paper: train = {0,10}% BNP × {−20,23,60}°C × {dry,sat};
validation = 5% BNP at {−20,23,50,60}°C (+ 0%/10% at 50°C saturated).
Full audit: [reports/data_audit.md](reports/data_audit.md).
