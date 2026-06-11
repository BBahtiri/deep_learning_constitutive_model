# Model card: `paper_faithful` (repaired LSTM PIDL)

**Role:** scientifically traceable baseline — the repaired, executable
version of the initial PIDL architecture from Bahtiri et al., CMAME 427
(2024) 117038. *Not* the broken legacy scripts (those are archived at the
repo root and cannot run).

**Artifact:** `artifacts/release/paper_faithful/` ·
**Config:** `configs/baseline.yaml` ·
**Load:** `ConstitutiveSurrogate.from_pretrained(model_name="paper_faithful")`

## Architecture (16 993 parameters)

Paper Fig. 2 structure with the documented corrections: LSTM (2×30) history
encoder over [C̃, Δt̃, ṽ_np, w̃, Θ̃] → Dense(2×30 swish) → 8 internal
variables z → PICNN free energy (2×30, convex in C̃, conditioned on [z, env],
anchored ψ(C=I)=0 exactly) → S = 2(s_ψ/s_C)∂ψ̂/∂C̃, σ = λ²S (Cauchy);
D = −s_ψ Σ ∂ψ̂/∂z·ż [MPa/s] with adaptive-β penalty (paper Eqs. 31–32).
Differences to the published description are corrections, listed defect-by-
defect in `docs/paper_to_code_mapping.md`.

## Reference performance (paper split, 10 unseen curves)

- condition-balanced validation MAE **5.73 MPa** (this artifact, seed 42;
  full-budget seed spread of the architecture family: 3.6–11.7)
- worst condition: 20.8 MPa (5 %, dry, 50 °C — strain partly outside the
  training support)
- robustness: noise-stable; **timestep-sensitive** (13.8 / 12.1 MPa when the
  same curves are re-sampled to 500 / 2000 steps)
- thermodynamics: ψ(C=I)=0 exact; D<0 on ~36 % of steps with magnitudes
  ≤ 1e-4 MPa/s (soft penalty)

## Intended use / limitations

Use for paper-oriented comparisons, ablation baselines and traceability.
For predictive deployment prefer `optimized_expint` (45 % lower MAE,
discretization-invariant). Validated domain (all models): −20…60 °C,
dry/saturated, v_np ∈ [0, 10] %, log strain ≤ 0.072, uniaxial cyclic
loading–unloading.
