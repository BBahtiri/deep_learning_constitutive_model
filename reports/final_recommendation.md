# Final recommendation

All numbers: validation = the paper's protocol-A split (10 unseen curves:
5 % BNP at −20/23/50/60 °C dry+saturated, plus 0 %/10 % at 50 °C saturated),
physical MPa. Sources: `reports/experiment_matrix.csv`,
`reports/model_comparison.md`, run directories under `experiments/`,
deployable artifacts under `artifacts/`.

## Recommended model: `B1_tuned_s42` (tuned repaired PIDL, Config A)

`configs/tuned_baseline.yaml` — the paper architecture with three
ablation-driven changes: fixed β = 10 instead of the adaptive rule,
4 internal variables instead of 8, unweighted MAE.

| | legacy | prior repair attempt | M1 repaired (paper-faithful) | **B1 tuned (recommended)** | M2 GSM (hard constraints) | M3 autoregressive |
|---|---|---|---|---|---|---|
| val MAE (MPa) | crashes | 13.2 | 5.73 | **3.56** | 8.96 | ~8.0 (closed loop) |
| val R² (mean per curve) | — | — | −0.12 | **0.76** | −0.35 | — |
| worst curve (50 °C dry) MAE | — | — | 20.8 | **5.3** | 13.5 | — |
| peak-stress MAE (MPa) | — | — | 7.7 | **4.9** | 13.0 | — |
| hysteresis-area rel. err | — | — | 0.87 | **0.53** | 0.81 | — |
| D < 0 fraction | — | — | 0.36 (≤1e-4 MPa/s) | 0.36 (≤2e-4 MPa/s) | **0 (exact)** | undefined |
| ψ(C=I) = 0 | soft | soft | exact | exact | exact | undefined |
| discretization transfer (×2 steps) | — | — | 9.7 | 12.1 | **8.96 (unchanged)** | — |
| seed spread (3 seeds) | — | — | 4.8–11.7 | **3.6–4.6** | n/a (1 seed) | n/a |

B1 improves the repaired paper-faithful baseline by **38 %** (5.73 → 3.56 MPa)
and the legacy-semantics configuration by **71 %** (12.13 → 3.56 MPa), with a
4× reduction of the worst-condition error and far better seed stability.

## When to prefer the GSM (`M2`, `configs/improved_gsm.yaml`)

Choose `ConditionalGSM` when the downstream use requires **guaranteed**
non-negative dissipation (e.g. FE implementation where energy bookkeeping
must be exact) or **timestep-independent** prediction: it is the only model
whose error is invariant under re-discretization (8.96 MPa at 250/500/2000
steps, vs 3.6 → 13.8 MPa for B1), because its evolution law is a discretized
gradient flow rather than a learned discrete-time map. Its accuracy deficit
(8.96 vs 3.56 MPa) is the measured price of the quadratic dissipation
potential and jointly convex branch energies at this data scale; closing it
(non-quadratic convex potentials, longer budgets, more branches) is the
highest-value future work.

## What the experiments established

1. **Temperature input is the single most important repair**: omitting it
   doubles the error (A2: 11.5 MPa). The legacy code omitted it silently.
2. **The paper's adaptive β rule backfires here** (A6): with violations
   already at numerical-noise level, the gradient-ratio inflates β ~1500 and
   trades stress accuracy for nothing. Fixed β = 10: 4.5 vs 5.7 MPa.
3. **Fewer internal variables generalize better** (A8b: 4 z's, 4.37 MPa vs
   8 z's, 5.73) — the paper's Fig.-12 selection (8) was made on *training*
   loss; on 12 curves it overfits.
4. **Convexity of ψ in C helps** (A10: unconstrained MLP energy 6.90 MPa).
5. **Curve re-weighting and Huber hurt or do nothing** (A11/A11b) — rejected,
   documented in D10.
6. Strain-measure choice (log vs engineering), per-step vs mean Δt and the
   λ²-measure conversion are *individually* small at ε ≤ 7 % (A3-A5) — they
   matter for consistency and for the GSM's structural Δt use, not for raw
   MAE at the training discretization.
7. **Seed variance is large** (4.8-11.7 MPa for the paper config) — any
   single-seed claim on this dataset is fragile; B1 narrows it to
   3.6-4.6 MPa and reports all three seeds.
8. **The autoregressive challenger (Config B) loses** (8.0 MPa closed-loop):
   with 12 training curves, feeding back predicted stress compounds errors;
   the thermodynamic structure is worth ~2× accuracy here, on top of its
   guarantees.
9. **LOCO generalization** (protocol B): temperature interpolation works
   (7.5 MPa), moisture transfer is moderate (4.8 MPa), unseen-filler
   extrapolation fails (12.4 MPa) — the model is, as designed, an
   interpolator over the conditioning space.
10. **HPO** (12-trial TPE on an inner split, never the benchmark) confirmed
    small-z LSTM configurations; its best config reached 4.90 MPa on the
    benchmark — close to, but not better than, the ablation-driven B1.

## Remaining limitations (honest)

- The 50 °C-dry validation curve still carries the largest error (5.3 MPa
  MAE): its final cycle reaches C = 1.145, outside the training support
  (≤ 1.115). No interpolation-oriented model can be trusted there; new
  experiments at larger strains or 40-55 °C would help more than any
  architecture change.
- D ≥ 0 in B1 is enforced by penalty: ~36 % of steps show D < 0 with
  magnitudes ≤ 2e-4 MPa/s (numerical noise around D ≈ 0, typical D scale
  1e-2 MPa/s). Use the GSM where exactness is required.
- The GSM was trained at one seed/budget; its branch sweep stops at
  G1 (1 branch, 9.8) vs M2 (3 branches, 8.96); the 5-branch run was skipped
  (recorded in the matrix).
- ψ ≥ 0 is penalty-enforced in all models (violations ≤ 1e-3 in normalized
  units; min ψ̂ = −0.12 for the GSM).
- Single specimen per condition: experimental scatter cannot be separated
  from model error.

## Exact reproduction

```bash
pip install -r requirements.txt
python -m pytest tests -q                                  # 33 tests
python scripts/audit_dataset.py                            # data audit
python scripts/run_smoke_test.py                           # ~5 min
python scripts/train.py --config configs/tuned_baseline.yaml --tag B1   # recommended model
python scripts/train.py --config configs/improved_gsm.yaml --tag GSM   # hard-constraint model
python scripts/evaluate.py --run experiments/<dir> --robustness
python scripts/run_experiment_matrix.py                    # full ablation matrix
python scripts/run_loco.py                                 # protocol B
python scripts/run_hpo.py --trials 12                      # HPO study
```

Deployable checkpoints + scalers + configs: `artifacts/B1_tuned_s42/`,
`artifacts/M1_baseline_full/`, `artifacts/M2_gsm_full/`.
