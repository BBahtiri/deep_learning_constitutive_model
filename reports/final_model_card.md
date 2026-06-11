# Model card: C3 "expint dt-free" (best_accuracy_model)

**Config:** `configs/expint_best.yaml` + `model.drop_dt_feature=true`
**Deployable artifact:** `artifacts/C3_expint_dtfree/` (weights, scalers,
resolved config, metrics; seed 42 of three statistically equivalent seeds)
**Campaign:** branch `mae-optimization`; details in
`reports/final_accuracy_optimization.md`.

## Architecture

Configuration-A thermodynamic latent-state model (no stress inputs):

- **Latent dynamics:** 2 × 40-unit `ExpIntCell` — exponential-integrator
  update s⁺ = s + (1 − exp(−Δt/τ))(g − s) with learned, bounded relaxation
  spectrum τ ∈ [0.05, 5000] s; physical Δt enters structurally only
  (no normalized-Δt input feature). Initial state from environmental
  conditions (v_np, w, 1/T-Kelvin embedding).
- **Internal variables:** z ∈ R⁸ = Dense(swish 2×30) on the latent state,
  L2-regularized (1e-4).
- **Free energy:** PICNN (2 × 48), convex in C̃, conditioned on z only
  (`condition_energy=false`); anchored so ψ(C=I, z, ·) ≡ 0 exactly.
- **Stress:** S = 2(s_ψ/s_C) ∂ψ̂/∂C̃ (corrected chain rule, s_ψ = s_σ s_C/2),
  reported as Cauchy σ = λ²S. **Dissipation:** D = −s_ψ Σ ∂ψ̂/∂z · ż [MPa/s],
  soft-penalized (β = 10) with ReLU(−D).
- 22 242 parameters; checkpoint 273 kB.

## Training

12 paper training curves (0/10 % BNP × −20/23/60 °C × dry/sat), resampled to
1000 uniform-time points, train-only scalers. MAE loss with unloading-branch
weight 1.5 and cycle-ramp 0.5 (mean-normalized); Nadam lr 9.08e-4,
exponential decay, clipnorm 1.39, full batch, ≤3000 epochs, early stop on
validation (patience 500). Seeds 42/7/123.

## Intended use & validity envelope

Uniaxial cyclic loading–unloading of nanoparticle-filled epoxy;
v_np ∈ [0, 10] % (interpolation; **unseen fillers outside this range fail**,
LOCO 12.4 MPa), Θ ∈ [−20, 60] °C, dry/saturated, log strain ≤ 0.072,
C = λ² ≤ 1.145, strain rates of the experimental protocol (~1 mm/min,
Δt 0.01–3 s tested). Stateful FE-style usage via `pidl.inference
.ConstitutiveSurrogate` (step/rollout, batch, CPU; 556 µs · step⁻¹ · curve⁻¹).

## Benchmark performance (10 unseen curves, 3 from-scratch seeds)

- condition-balanced MAE **3.14 ± 0.07 MPa** (3-seed ensemble: 2.81)
- worst condition 6.46 MPa (5 %, saturated, −20 °C; ~8 % of peak)
- mean R² 0.85; peak-stress MAE 4.31 MPa; hysteresis-area rel. err 0.42
- discretization-invariant: 3.04 / 3.09 / 3.03 MPa at 1000 / 500 / 2000 steps
- noise σ=0.02 → 3.23 MPa; truncated histories → 2.46 MPa

## Thermodynamics

ψ(C=I)=0 exact; ψ convex in C by construction; D ≥ 0 **not** guaranteed:
24–41 % of steps have small negative D (min −7.1e-3 MPa/s ≈ noise scale);
ψ̂ < 0 on ≤ 14.6 % of states (min −0.026 normalized). If hard guarantees are
required use the strict-thermo model (`artifacts/M2_gsm_full`, 8.96 MPa,
zero violations) and accept the accuracy gap.

## Limitations

Single specimen per condition; final-cycle kinematics of the 50 °C curves
partly extrapolative; interpolation-oriented by design; slower inference
than the LSTM variant (eager loop); softening between cycles captured
implicitly (no explicit damage variable — not justified by residuals after
the H3/H4 loss shaping).
