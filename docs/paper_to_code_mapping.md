# Paper-to-code mapping and defect audit

**Paper:** B. Bahtiri, B. Arash, S. Scheffler, M. Jux, R. Rolfes,
*A thermodynamically consistent physics-informed deep learning material model for short
fiber/polymer nanocomposites*, CMAME 427 (2024) 117038.

**Legacy code audited:** `Main_ML.py`, `DL_model.py`, `misc.py` at commit `ffc9cd5`
(= `origin/main`). The legacy files are preserved untouched at the repo root and on the
branch `prior-session-work` (folder `legacy/`). All line numbers below refer to the
legacy files at that commit.

**Verdict legend:** ✅ correct · 🟡 incomplete/ambiguous · ❌ incorrect · 💥 runtime defect

---

## 1. Inputs (paper §3.3, Fig. 2)

Paper input vector: `x^{t+1} = {C^{t+1}, Δt^t, w_w^{t+1}, v_np^{t+1}, v_f^{t+1}, Θ^{t+1}}`.
For the experimental (isotropic) case v_f ≡ 0 and only I1, I2, I3 are used (§4.3).

| # | Element (paper) | Legacy location | Verdict | Finding / required correction | Test |
|---|---|---|---|---|---|
| 1.1 | Strain measure ε (raw data) | `misc.py:167` `trueStrain + 1.0` | 🟡 | Raw key is `trueStrain` (logarithmic/Hencky strain; values ≤ 0.07). The legacy code converts to a stretch-like quantity by adding 1, i.e. treats it as **engineering** strain. Physically λ = exp(ε_true); at ε ≤ 0.07 the two differ by < 0.25 % in λ, so this is a small but unjustified approximation. **Correction:** `λ = exp(trueStrain)` by default, `1+ε` kept as a config option; ablation #5 quantifies the difference. | `tests/test_data_loading.py::test_strain_transformations`; ablation `strain_transform` |
| 1.2 | Stretch λ | not computed | ❌ | The legacy "C" input is `1+ε` (a stretch), **not** the right Cauchy–Green component. | see 1.3 |
| 1.3 | Right Cauchy–Green C = λ² (paper Eq. 8, uniaxial reduction C = λ²) | absent | ❌ | The free-energy network receives normalized `1+ε` directly. The paper requires C (or invariants of C). **Correction:** repaired pipeline computes `C = λ²` (uniaxial scalar reduction) and optionally the isotropic invariants under an isochoric assumption (`I1 = λ²+2/λ`, `I2 = 2λ+1/λ²`, `I3 = 1`). | `tests/test_data_loading.py::test_C_from_lambda` |
| 1.4 | Invariant inputs I1..I3 (Eq. 10, §4.3) | absent | 🟡 | Not implemented in the legacy code (scalar surrogate used instead). For uniaxial data with one independent kinematic DOF the scalar C carries the same information; invariants are provided as a config option (`inputs.kinematics: C \| invariants_iso`). | `tests/test_data_loading.py::test_invariants_iso` |
| 1.5 | Temperature Θ | `misc.py:438-442` (parsed), `DL_model.py:299-304` (LSTM input) | ❌ **critical** | Temperature is parsed from the filename and put into the feature array, **but it is never fed to any network**: `combined_input_for_lstm = [C, Δt, v_np, w]` (DL_model.py:299-304) omits feature 4 (Θ), and the ψ-network input is `[z, C]` only (DL_model.py:348). The legacy model is physically incapable of distinguishing −20 °C from 60 °C except through Δt/strain-range artifacts. **Correction:** Θ is part of the encoder input and (configurably) the energy input. | `tests/test_no_leakage.py::test_temperature_is_consumed` (gradient of output w.r.t. Θ must be non-zero) |
| 1.6 | Moisture w | `misc.py:434-436`, used in LSTM input | ✅ | Parsed (`1→0 dry`, else `1 saturated`) and consumed. | dataset audit cross-check |
| 1.7 | Nanoparticle content v_np | `misc.py:429-432`, used in LSTM input | ✅/🟡 | Parsed (`1→0 %`, `2→5 %`, else `10 %`) and consumed. Magnitude (0/5/10) is normalized later, OK. Filename map verified against the paper split in the dataset audit. | `reports/data_audit.md` inventory |
| 1.8 | Timestep Δt (paper: per-step Δt^t) | `misc.py:176-179` | ❌ | `deltaT = np.mean(np.diff(timeVec_res))` — a **single scalar mean Δt per experiment** is broadcast over all timesteps. Real Δt varies (0.01–0.11 s). Rate effects within a sequence are erased, and the dissipation rate D = Δz/Δt uses the wrong denominator. **Correction:** carry the physical per-step Δt sequence; resampling preserves the true time axis. Ablation #4 quantifies mean-Δt vs per-step Δt. | `tests/test_data_loading.py::test_dt_sequence_physical` |
| 1.9 | Stress as input | `misc.py:462`, `Main_ML.py:236-239` | 🟡 | Measured stress is appended as input feature 5. In `DL.call()` it is **unused** (dead feature), so there is no teacher-forcing leak at runtime — but it is misleading and inflates the scaler bookkeeping. The paper does not list stress as an input. **Correction:** removed from Config A; an explicitly autoregressive **Config B** challenger feeds back *its own predicted* stress (never measured future stress) at inference. | `tests/test_no_leakage.py::test_no_stress_input_config_a` |

## 2. Architecture (paper §3.4, Eqs. 23–25, 28–29)

| # | Element | Legacy location | Verdict | Finding / correction | Test |
|---|---|---|---|---|---|
| 2.1 | LSTM history encoder F_lstm: x^{t+1} → h^{t+1} (Eq. 23) | `DL_model.py:164-175, 307-320` | 🟡 | Two stacked LSTMs, OK in principle. Input misses Θ (see 1.5). The h-sequence is shifted by prepending h(0)=0 so that z(0) exists; acceptable. | smoke test |
| 2.2 | F_znn: h^{t+1} → z^{t+1} (Eq. 24, swish + linear last) | `DL_model.py:179-185, 324-327` | ✅ | Two swish TimeDistributed layers + linear output. Matches paper. | smoke test |
| 2.3 | F_ψnn: [z, I(C)] → ψ (Eq. 25) with PICNN structure (Eqs. 28-29), convex in I, non-convex in z | `DL_model.py:190-200, 348-351` | 🟡 | Legacy ψ-net: softplus(any W) → softplus(NonNeg W) → linear(NonNeg W, no bias). This makes ψ **jointly convex in (z, C)** — stricter than the paper (convexity required only in I/C; convexity in z is an un-justified restriction on the inelastic response). No passthrough (skip) connections of the PICNN are implemented. **Correction:** proper PICNN: convex path in C with NonNeg internal weights + skip connections; unconstrained conditioning path for (z, env). | `tests/test_stress_derivation.py::test_psi_convex_in_C` (second-derivative check) |
| 2.4 | ψ ≥ 0 by construction (softplus σ_L, W_L, b_L ≥ 0) | `DL_model.py:194-200` | 🟡 | Output layer NonNeg ⇒ raw ψ ≥ 0, but the reference-anchoring subtraction (2.6) destroys it; a soft penalty (weight 10, hard-coded) patches it back. **Correction:** anchor by subtracting ψ(C=I, z(t), ·) (state-dependent offset, see §2.6) so ψ̂(C=I)=0 exactly and convexity in C + minimum at C=I keeps ψ̂ ≥ 0 in tension/compression along the loading path. | `tests/test_stress_derivation.py::test_reference_state` |
| 2.5 | Internal-variable rate ż = Δz/Δt (Eq. 26) | `DL_model.py:368-373` | 🟡 | Forward difference OK, but Δt is the broadcast scalar mean (defect 1.8) and z is the *normalized-scale* network output while τ = ∂ψ/∂z is in mixed units (see 4.3). | `tests/test_dissipation.py` |
| 2.6 | Reference state ψ(C=I)=0 (§3.4) | `DL_model.py:336-355` | 🟡 | Implemented as ψ(t) − ψ(t=0) per sequence, assuming the first sample is the reference state. True for these experiments (ε(0)=0) **after** resampling, but couples the offset to z(0) instead of the reference condition C=I; for any sequence not starting unloaded it is wrong. **Correction:** subtract ψ(C_ref=I, z(t), env) evaluated at every t (standard energy-correction construction), making ψ̂(C=I, ·) ≡ 0 identically. | `tests/test_stress_derivation.py::test_reference_state` |

## 3. Stress derivation and stress measure (paper Eqs. 7, 9; σ = J⁻¹ F S Fᵀ)

| # | Element | Legacy location | Verdict | Finding / correction | Test |
|---|---|---|---|---|---|
| 3.1 | S = 2 ∂ψ/∂C (Eq. 9) | `DL_model.py:392-400` | ❌ **critical** | Legacy computes `2 * ∂ψ̃/∂C̃` where ψ̃ is the *raw network output* (dimensionless) and C̃ the *normalized* strain feature, then treats the result directly as **normalized stress**. Missing factor `s_ψ/s_C` from the chain rule; the net can absorb a constant, **but** the subsequent un-normalization (3.3) introduces an affine *offset* that cannot be absorbed consistently (see 3.3). **Correction:** ψ_phys = s_ψ·ψ̃; S_phys = 2 (s_ψ/s_C) ∂ψ̃/∂C̃ with C̃=(C−m_C)/s_C; documented scale s_ψ. | `tests/test_chain_rule.py` (analytic quadratic energy: machine-precision recovery) |
| 3.2 | Stress measure of experimental target | n/a | 🟡 | `expStress` is in MPa; per the paper §3.5 the loss is formulated on **Cauchy stress** (σ = J⁻¹ F S Fᵀ). Uniaxial reduction with isochoric assumption: σ = λ² S, P₁ᵢₒₗₐ = λ S. The legacy code applies **no** measure conversion (predicted "S-like" gradient compared to measured σ directly). **Correction:** model predicts S = 2∂ψ/∂C, converts to the configured experimental measure (`stress_measure: cauchy` default; `pk1`, `pk2` options); conversion documented in `docs/implementation_decisions.md`. | `tests/test_stress_derivation.py::test_measure_conversion` |
| 3.3 | Un-normalization of stress | `DL_model.py:511-515`, `unnormalize_output` (228-237) | ❌ **critical** | The gradient-based prediction is mapped to physical units via `(x̃+1)/2·s + m` with `m = min(σ)`, `s = range(σ)`. The **offset m** means: gradient 0 (e.g. at C = I where ψ is minimal) maps to σ = m + s/2 ≈ midpoint ≠ 0. The trained network is forced to fake a non-zero energy gradient at the reference state to predict zero stress — thermodynamic consistency between ψ and σ is silently broken. **Correction:** physical stress is computed *first* (3.1, 3.2); the supervised loss normalizes both prediction and target with the *same* purely-multiplicative stress scale (`σ̃ = σ/s_σ`). Zero stress ⇔ zero gradient is preserved. | `tests/test_chain_rule.py::test_zero_strain_zero_stress` |

## 4. Dissipation (paper Eq. 7b, 26; D ≥ 0)

| # | Element | Legacy location | Verdict | Finding / correction | Test |
|---|---|---|---|---|---|
| 4.1 | τ = ∂ψ/∂z | `DL_model.py:362` | 🟡 | Gradient of normalized ψ w.r.t. raw z. Consistent *only* up to the unknown ψ scale. | `tests/test_dissipation.py` |
| 4.2 | D = −Σ τ ż | `DL_model.py:379-387` | 🟡 | Sign and reduction OK; τ taken at interval end (t+1) vs ż over [t, t+1] — acceptable first-order choice, kept. | same |
| 4.3 | Dissipation units | `DL_model.py:386-387` | ❌ | Multiplied by `max_psi_heuristic = max(σ)·max(C_feature)` (`Main_ML.py:389-391`) — an ad-hoc, dimensionally arbitrary patch (units MPa·stretch, not MPa/s). **Correction:** D_phys = −s_ψ Σ ∂ψ̃/∂z · Δz/Δt_phys [MPa/s = MJ m⁻³ s⁻¹], with s_ψ the documented free-energy scale. | `tests/test_dissipation.py::test_units_and_sign` |
| 4.4 | D ≥ 0 enforcement, ReLU(−D) (paper §3.5) | `DL_model.py:408-409` | 🟡 | Penalty `mean(ReLU(−D)) × 10.0` hard-coded; paper's adaptive β (Eqs. 31-32) **not implemented** (`Main_ML.py:194` sets the adaptive trigger to 999999 ⇒ permanently off). **Correction:** adaptive β per Eqs. 31-32 implemented + configurable fixed-β fallback (ablation #6); improved model additionally offers D ≥ 0 **by construction** via a convex dissipation potential (GSM). | `tests/test_dissipation.py::test_adaptive_beta_update` |

## 5. Normalization (paper Eq. 27)

| # | Element | Legacy location | Verdict | Finding / correction | Test |
|---|---|---|---|---|---|
| 5.1 | x̃ = (x − m_f)/s_f, m_f = (max+min)/2, s_f = (max−min)/2 | `Main_ML.py:349-362` | ✅ (algebra) | Implemented as `(x−min)/range·2−1` — algebraically identical to Eq. 27. | `tests/test_scaling.py::test_roundtrip` |
| 5.2 | Train-only statistics | `Main_ML.py:349-350` | ✅ | Stats computed on training tensors only; validation reuses them. Preserved in the repaired `FeatureScaler` with an explicit `fit(train_only)` contract and serialization. | `tests/test_no_leakage.py::test_scaler_train_only` |
| 5.3 | Constant features | `Main_ML.py:355` | ✅/🟡 | `s==0 → 1.0` guard exists. Repaired scaler handles it explicitly and records the flag. | `tests/test_scaling.py::test_constant_feature` |
| 5.4 | Un-normalization | `DL_model.py:228-246` | 💥/❌ | Function itself is the inverse of 5.1, but is *misapplied* to a derivative quantity (see 3.3). `normalize_input` divides by `scale` then `*2−1` — inconsistent with `unnormalize_output` (which multiplies before adding offset); luckily unused. **Correction:** single tested `FeatureScaler.transform/inverse_transform` pair used everywhere. | `tests/test_scaling.py` |

## 6. Loss (paper §3.5, Eqs. 30–32)

| # | Element | Legacy location | Verdict | Finding / correction | Test |
|---|---|---|---|---|---|
| 6.1 | L_σ (MAE on normalized σ) | `DL_model.py:570-575` | ✅/🟡 | `loss=['mae']` matches the paper. Repaired code adds Huber and curve-aware weighting as configurable alternatives (ablation #11). | training logs |
| 6.2 | L_d = β·ReLU(−D) | `DL_model.py:408-409` | 🟡 | Fixed weight 10.0; see 4.4. | `tests/test_dissipation.py` |
| 6.3 | Adaptive β (Eqs. 31-32) | absent | ❌ | Not implemented. **Correction:** implemented (gradient-statistics rule, α: 0.2 → 0.05 decay). | unit test + logged β trace |
| 6.4 | ψ ≥ 0 penalty | `DL_model.py:415-416` | 🟡 | Weight 10 hard-coded; needed only because of anchoring defect 2.4/2.6. | — |
| 6.5 | Per-term loss logging | absent | ❌ | Only the aggregate Keras loss is visible. **Correction:** custom train step logs L_σ, L_d, L_ψ<0, L_ref, L_reg, β, total separately. | training CSV columns |

## 7. Training & software engineering (paper §4.3, Table 5)

| # | Element | Legacy location | Verdict | Finding / correction |
|---|---|---|---|---|
| 7.1 | Constructor call | `Main_ML.py:477-487` vs `DL_model.py:138-140` | 💥 | Keyword names don't match (`s_all=` vs parameter `s_all_inputs`, `max_psi=` vs `max_psi_heuristic`). **TypeError on first run.** |
| 7.2 | `setTraining` call | `Main_ML.py:507-517` vs `DL_model.py:520-522` | 💥 | `learning_rate_schedule=` vs parameter `learning_rate_schedule_val`. **TypeError.** |
| 7.3 | Missing imports | `DL_model.py` (uses `os` at 593, `sys` at 212/597) | 💥 | `import os`, `import sys` absent → NameError in `setTraining` and error paths. |
| 7.4 | Blocking plots | `Main_ML.py:286-328` | 💥 | `plt.figure()+plt.pause()` per curve; hangs headless runs, leaks figures. **Correction:** Agg backend, `savefig` only. |
| 7.5 | Seeds / determinism | absent | ❌ | No Python/NumPy/TF seeds. **Correction:** seeded everywhere + `tf.config.experimental.enable_op_determinism()` option. |
| 7.6 | Dependency pinning | absent (legacy) | ❌ | **Correction:** `requirements.txt` with pinned versions. |
| 7.7 | Checkpoint/scaler artifacts | `DL_model.py:592-608` | 🟡 | Weights-only checkpoint to hard-coded `./checkpoints/checkpoint`; scalers never saved (predictions not reproducible after restart). **Correction:** versioned experiment dir with weights + scaler JSON + config + metrics. |
| 7.8 | Hyperparameters vs Table 5 | `Main_ML.py:183-209` | 🟡 | layer 30/30, 8 internal vars, 5000 epochs match Table 5; lr = 1e-4 (paper: 5e-4); batch 16 (paper case 2: unstated). Made configurable in YAML. |
| 7.9 | Validation split | `data_experiments_train/`, `data_experiments_validation/` | ✅ | Folders match the paper: train = {0,10} % v_np × {−20,23,60} °C × {dry,sat}; validation = 5 % at {−20,23,50,60} °C + 50 °C saturated curves of 0 %/10 %. Verified file-by-file in `reports/data_audit.md`. No timestep-level mixing (split is per experiment file). |
| 7.10 | Keras compat | `DL_model.py:314` `get_initial_state(inputs)` | 🟡 | Signature changed in Keras 3; pipeline pinned to TF 2.15/Keras 2 and repaired code avoids the call entirely (uses `tf.zeros`). |

## 8. Resampling (not in paper; introduced by legacy repo)

| # | Element | Legacy location | Verdict | Finding / correction |
|---|---|---|---|---|
| 8.1 | Cubic `ndimage.zoom` to 1000 points | `misc.py:72-118` | 🟡/❌ | Cubic spline zoom of stress/strain/time: (a) can overshoot at sharp load reversals, (b) zooming `timeVec` can produce *negative* Δt at the tail — patched by silently chopping 10 points (`misc.py:185-198`), (c) per-step Δt discarded (defect 1.8). **Correction:** time-uniform linear resampling on the *original time axis* (no overshoot, preserves cycle geometry to first order), per-step Δt kept; resampling-fidelity check (peak stress, residual strain, hysteresis area raw-vs-resampled) in the dataset audit. |

---

## Summary of blocking defects (fixed in the repaired baseline)

1. 💥 7.1/7.2/7.3 — the published pipeline does not run at all.
2. ❌ 1.5 — temperature is never consumed by any network.
3. ❌ 3.1/3.3 — energy→stress chain rule without scale factors **plus** affine offset in stress un-normalization breaks σ(C=I)=0 and the ψ–σ relation.
4. ❌ 4.3 — dissipation in arbitrary units via `max_psi` heuristic.
5. ❌ 1.8/8.1 — physical Δt destroyed (mean scalar) and cubic-zoom artifacts.
6. ❌ 6.3 — adaptive physics weighting from the paper absent.
7. 🟡 1.1/1.3 — strain semantics unverified (`trueStrain+1`), no C = λ².
8. 🟡 2.3 — convexity imposed in z (too strict) yet no PICNN skip paths in C.

Each correction is implemented in `src/pidl/` and covered by the test files named above.
