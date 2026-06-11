# Change log — repaired branch

Every change is traceable: legacy code untouched at the repo root
(commit `ffc9cd5` = origin/main); the prior partial repair is preserved on
branch `prior-session-work`; all new work lives in commits on branch
`repaired` and is summarized here. Defect numbers reference
`docs/paper_to_code_mapping.md`.

## [1.0.0] — 2026-06-10 (branch `repaired`)

### Added — infrastructure (Phase 2)
- `src/pidl/` package; `requirements.txt` (pinned: TF 2.15.1, numpy 1.26.4,
  scipy 1.15.3, …); `configs/*.yaml` exposing every formerly hard-coded
  constant; `scripts/train.py` (CLI with dot-path overrides, custom splits),
  `scripts/evaluate.py`, `scripts/run_smoke_test.py`,
  `scripts/run_experiment_matrix.py`, `scripts/run_loco.py`,
  `scripts/run_hpo.py`, `scripts/audit_dataset.py`, `scripts/make_reports.py`;
  structured logging (console + per-run `train.log`); seeded determinism
  (`utils.set_seeds`, optional `enable_op_determinism`); versioned experiment
  directories storing weights + scalers + resolved config + split + history.
- `tests/` — 33 unit tests (scaling round-trip & Eq.-27 convention, chain
  rule vs analytic energy & finite differences, measure conversion, PICNN
  convexity, reference anchoring, dissipation consistency/units/sign,
  GSM hard D≥0, zero-Δt guard, adaptive-β machinery, per-term loss logging,
  data loading/strain transforms/cycle detection, scaler train-only contract,
  temperature-consumption gradient check, closed-loop autonomy, split-overlap
  guard).

### Fixed — defects in the legacy implementation (Phases 1–5)
- 💥 7.1/7.2: `DL(s_all=…)` / `setTraining(learning_rate_schedule=…)`
  keyword mismatches (TypeError on first run; evidence:
  `reports/legacy_crash_evidence.txt`).
- 💥 7.3: missing `import os/sys` in `DL_model.py`.
- 💥 7.4: blocking `plt.pause` loops → Agg backend, savefig only.
- ❌ 1.5: temperature parsed but never fed to any network → encoder + energy
  conditioning; gradient-tested.
- ❌ 3.1/3.3: normalized-space energy gradient treated as normalized stress
  and un-normalized with an affine offset (breaks σ(C=I)=0) → explicit scale
  chain ψ_phys=s_ψψ̂, S=2(s_ψ/s_C)∂ψ̂/∂C̃, s_ψ=s_σs_C/2; stress scale purely
  multiplicative.
- ❌ 3.2: no stress-measure conversion → configurable Cauchy (default,
  σ=λ²S) / PK1 / PK2.
- ❌ 4.3: dissipation scaled by `max(σ)·max(C)` heuristic → physical
  D=−s_ψΣ∂ψ̂/∂z·ż [MPa/s].
- ❌ 1.8/8.1: scalar mean Δt + cubic `ndimage.zoom` (negative-dt tail hack)
  → physical per-step Δt; uniform-time linear resampling (audited <0.1 %
  distortion).
- ❌ 6.3: paper's adaptive β (Eqs. 31–32) absent → implemented (EMA of
  gradient ratio, α 0.2→0.05, configurable).
- ❌ 6.5: only aggregate loss visible → per-term loss logging
  (L_σ, L_d, L_ψ<0, L_reg, total, β, grad norm, val diagnostics).
- 🟡 1.1: `trueStrain+1` → λ=exp(ε) default (log-strain semantics),
  engineering kept as ablation A5.
- 🟡 1.3: stretch-like feature → C=λ² (invariants I1,I2 optional, A12).
- 🟡 2.3/2.4/2.6: ad-hoc energy net & per-sequence t=0 subtraction → PICNN
  (convex in C, non-convex in z/env) with exact anchoring
  ψ̂=ψ(C̃,z,e)−ψ(C̃_ref,z,e) ⇒ ψ(C=I)≡0.
- 🟡 1.9: measured stress removed from model inputs (Config A); explicit
  autoregressive Config B is separate and closed-loop evaluated.
- 🟡 5.2 retained (train-only scaler stats) but formalized in a serialized
  `FeatureScaler` with leakage tests.

### Added — models (Phases 6–7)
- `RepairedPIDL` (Config A): paper architecture, corrected; Huber loss and
  inverse-peak curve weighting options; gradient clipping; exponential LR
  decay; early stopping.
- `ConditionalGSM` (improved): equilibrium + N non-equilibrium PICNN branch
  energies; internal variables integrated by a gradient flow
  z⁺=z+Δt·M(h;env)·τ with M=LLᵀ⪰0 from a recurrent encoder ⇒ **D≥0 by
  construction**; direction-preserving Δz norm clip.
- `AutoregressiveRNN` (Config B challenger): teacher-forced training,
  strictly closed-loop inference.

### Added — evaluation & experiments (Phases 8–10)
- Metrics: MAE/RMSE/NRMSE/relL2/R²/max-error; per-cycle peak stress,
  residual strain, loading/unloading slopes, hysteresis area, softening;
  per-condition grouping + heatmaps; thermodynamic diagnostics (D<0 fraction
  & magnitude, min D, ψ<0 fraction, anchoring error, gradient finiteness,
  z/ψ/D trajectory plots).
- Robustness suite (protocol C): input noise, truncated histories,
  re-discretization (500/2000 steps), multi-seed runs.
- LOCO splits (protocol B): unseen temperature (23 °C, −20 °C), unseen
  moisture, unseen v_np, unseen (60 °C, sat) combination.
- Ablation matrix (`reports/experiment_matrix.csv`): legacy-semantics bundle,
  temperature, measure conversion, mean-Δt, strain transform, fixed β,
  conditioning placement, n_internal, LSTM/GRU, MLP vs PICNN, loss type,
  curve weighting, invariants, GSM branch count, seeds.
- Compact Optuna HPO on an inner (non-benchmark) split.

### Changed
- `README.md` replaced (original preserved at `git show ffc9cd5:README.md`).
