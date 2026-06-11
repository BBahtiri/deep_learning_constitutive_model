# Model card: `optimized_expint` (exponential-integrator PIDL, C3)

**Role:** recommended default for predictive deployment — winner of the
staged MAE-optimization campaign (`reports/final_accuracy_optimization.md`).

**Artifact:** `artifacts/release/optimized_expint/` ·
**Config:** `configs/expint_best.yaml` + `model.drop_dt_feature=true` ·
**Load:** `ConstitutiveSurrogate.from_pretrained(model_name="optimized_expint")`
(also the result of `from_pretrained()` with no argument)

## Architecture (22 242 parameters)

Same thermodynamic structure as `paper_faithful` (internal variables →
convex PICNN free energy → stress/dissipation via AD, ψ(C=I)=0 exact) with
three substitutions discovered by residual-driven search:

1. **Latent dynamics:** 2 × ExpIntCell(40) — s⁺ = s + (1−e^(−Δt/τ))(g−s),
   a learned relaxation spectrum τ ∈ [0.05, 5000] s (neural generalized-
   Maxwell ladder). Physical Δt enters *structurally only*; the update is
   unconditionally stable and converges to its ODE limit as Δt → 0.
2. **Temperature:** Arrhenius-style normalized 1/T(K) input; initial latent
   state generated from (v_np, w, 1/T).
3. **Training:** unloading-weighted (×1.5) + cycle-ramped MAE; z ∈ R⁸ with
   activity L2; energy conditioned on z only.

## Reference performance (paper split, 3 from-scratch seeds)

- condition-balanced validation MAE **3.14 ± 0.07 MPa**
  (released artifact = seed 42: 3.04; 3-seed ensemble: 2.81)
- mean R² 0.85; worst condition 6.46 MPa (5 %, saturated, −20 °C ≈ 8 % of peak)
- **discretization-invariant:** 3.04 / 3.09 / 3.03 MPa at 1000 / 500 / 2000
  steps; noise σ=0.02 → 3.23 MPa; truncated histories → 2.46 MPa
- thermodynamics: ψ(C=I)=0 exact; ψ convex in C; D<0 on 24–41 % of steps at
  ≤ 1e-4 MPa/s (soft penalty — see `strict_gsm` if a hard guarantee is needed)

## Intended use / limitations

Default for accuracy-focused simulation and FE surrogate use (stateful
`step()` API, 556 µs/step eager — compile the rollout for production).
Soft thermodynamic enforcement; interpolation-oriented (unseen filler
fractions fail); single specimen per condition underlying the data.
