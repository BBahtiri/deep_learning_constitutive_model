# Repaired baseline: reproduction of the paper's experimental case

Run: `experiments/20260610-092656_baseline_full` (config `configs/baseline.yaml`,
seed 42, TF 2.15.1 CPU, full-batch Nadam, adaptive β, early stop at epoch 772,
best epoch 271, ~5 min wall clock). Evaluation artifacts in
`<run>/evaluation/` (plots: `val_overview.png`, `curves/`, `val_thermo.png`,
`loss_curves.png`, heatmaps; machine-readable: `metrics.json`,
`val_per_curve.csv`, `val_cycles.csv`).

## Why this is a *reproduction*, not the legacy code

The legacy pipeline crashes before training (`reports/legacy_crash_evidence.txt`).
The repaired baseline keeps the paper's architecture and hyperparameters
(LSTM 2x30 → z (8) → energy net 2x30, MAE, adaptive β of Eqs. 31-32,
lr 5e-4) and fixes the defects listed in `docs/paper_to_code_mapping.md`
(temperature consumed, corrected scaling chain, physical Δt, PICNN energy,
exact ψ(C=I)=0 anchoring, multiplicative stress scale).

## Headline numbers (paper split: train 0/10 % BNP, validate 5 % + 50 °C)

| metric (validation, 10 unseen curves) | value |
|---|---|
| MAE | **5.73 MPa** |
| RMSE | 10.49 MPa |
| mean NRMSE (per curve, range-normalized) | 0.21 |
| mean relative L2 | 0.35 |
| peak-stress MAE (per cycle) | 7.74 MPa |
| residual-strain MAE | 4.7e-5 (-) |
| hysteresis-area relative error | 0.87 |
| training MAE (12 curves) | 2.32 MPa |

Comparison anchors: the prior repair attempt preserved in
`prior-session-work` reached **13.2 MPa** validation MAE on the same split;
the legacy code produces no number (crash).

## Per-condition picture

Errors are strongly condition-dependent (full table:
`evaluation/val_per_curve.csv`, heatmap: `val_heatmap_MAE.png`):

- **-20 °C and 23 °C: good.** MAE 1.5-6.4 MPa on curves peaking at 60-76 MPa
  (R² 0.88-0.98); the stiff, nearly elastic response and the moisture effect
  at 5 % BNP interpolate well.
- **60 °C: good in magnitude** (MAE 2.6-3.3 MPa) but R² is low (≈ 0-0.46)
  because the curves only reach ~14 MPa - relative hysteresis errors
  dominate, consistent with the paper's own observation that
  high-temperature hysteresis/softening is the hardest regime (Sec. 4.3).
- **50 °C (never seen in training): the failure mode.**
  `epoxy_2_1_3` (5 %, dry, 50 °C) has MAE 20.8 MPa and R² = -7.3. Error
  decomposition (per-decile analysis): the prediction is acceptable for the
  first cycles, degrades through the curve, and explodes (114 MPa predicted
  vs 29 MPa measured) in the final cycle where C = λ² reaches 1.145 -
  **beyond the training support C ≤ 1.115**. This is simultaneous
  temperature interpolation (50 °C between 23 and 60) *and* kinematic
  extrapolation; the convex-in-C energy guarantees a monotonically stiffening
  gradient where the real material softens. The saturated 50 °C curves
  (epoxy_1_2_3, 2_2_3, 3_2_3), which stay closer to the training strain
  range, come in at 4.2-5.8 MPa MAE.

## Thermodynamic diagnostics (validation)

| diagnostic | value |
|---|---|
| fraction of steps with D < 0 | 0.357 |
| min D | -4.3e-3 MPa/s |
| mean magnitude of violations | 3.0e-5 MPa/s |
| fraction ψ̂ < 0 | 0.008 (min ψ̂ = -5.9e-4) |
| ψ(C=I) anchoring error | 0.0 (exact by construction) |
| gradients finite | yes |

The dissipation violations are *frequent but tiny*: the adaptive β (reaching
~1500) suppresses their magnitude to ~1e-5 MPa/s against typical dissipation
scales of ~1e-2 MPa/s, i.e. the violations are numerical-noise-level
sign flips around D ≈ 0, not physical violations. The improved GSM model
eliminates them exactly (see `reports/model_comparison.md`).

## Loss behaviour

`history.csv` logs every term separately (L_σ, L_d, L_ψ<0, L_reg, total, β,
grad-norm, validation diagnostics). Validation L_σ reaches its optimum at
epoch 271 and slowly degrades afterwards (mild overfitting of the 12-curve
training set); early stopping restores the best weights. β adapts from 1 to
O(10³) within 50 epochs - the gradient-ratio rule (Eqs. 31-32) compensates
the small magnitude of L_d exactly as intended in the paper.

## Robustness (protocol C, see model_comparison.md for the GSM)

| test | MAE (MPa) |
|---|---|
| clean validation | 5.73 |
| strain-channel noise σ=0.005 (normalized C units) | 5.74 |
| strain-channel noise σ=0.02 | 5.86 |
| truncated histories (first half) | 3.78 |
| re-discretized to 500 steps (train: 1000) | 14.49 |
| re-discretized to 2000 steps | 9.69 |

Noise robustness is excellent and truncation behaves sensibly (early cycles
are easier). **Discretization transfer is the structural weakness of the
discrete-RNN formulation**: the LSTM sees per-step Δt double or halve and its
learned discrete dynamics do not rescale exactly - one of the main
motivations for the GSM model, whose evolution law z⁺ = z + Δt·M·τ carries
Δt structurally.
