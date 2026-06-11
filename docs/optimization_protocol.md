# Optimization protocol (locked before the search campaign)

Branch `mae-optimization`, starting commit `b0fbfb5`. This document defines
the objective and the three evaluation layers used by every experiment in the
campaign. It is frozen before the first HPO trial; any later amendment must
be recorded in the "Amendments" section at the bottom.

## Objective: condition-balanced validation MAE [MPa]

For each experimental condition i (one curve per condition in this dataset),
compute MAE_i over that curve's timesteps in physical MPa; the score is the
unweighted mean over conditions:

    Score_MAE = (1/N_cond) * sum_i MAE_i

This is exactly what `pidl.evaluation.evaluate_split` reports as `MAE`
(mean of the per-curve MAE column) — *not* a timestep-pooled MAE, so long or
easy curves do not dominate. Secondary metrics (always reported, never used
as the tuning score): worst-condition MAE, RMSE, relL2, R², peak-stress /
unloading-slope / residual-strain / hysteresis-area / softening errors, seed
variance, negative-dissipation and free-energy diagnostics, discretization
robustness, inference stability.

## Layer A — inner grouped validation (the ONLY tuning oracle)

Grouped, curve-level splits **within the 12 paper training curves**. The 10
benchmark curves are never visible to any Layer-A computation (training,
scaler fitting, model selection, pruning, or promotion decisions).

Three temperature folds (temperature is the dominant factor and the known
failure axis):

| fold | held-out inner-val curves | trains on |
|---|---|---|
| F23  | all 4 curves at 23 C  | -20 C and 60 C curves (8) |
| Fm20 | all 4 curves at -20 C | 23 C and 60 C curves (8) |
| F60  | all 4 curves at 60 C  | -20 C and 23 C curves (8) |

- **Stage-1 screening score** = condition-balanced MAE on fold F23, 1 seed
  (interpolation fold; cheapest informative signal).
- **Stage-2/3 score** = mean of the three fold scores ("CV3"), averaged over
  seeds for promoted candidates (>= 3 seeds at Stage 3).
- Scalers are fitted per fold on that fold's training curves only
  (`prepare_data` contract, tested by `tests/test_no_leakage.py`).

Stage-1 budgets use shortened training (config override) — identical for all
candidates inside a stage so scores are comparable.

## Layer B — paper-oriented benchmark (locked, promoted models only)

Train on the 12 paper training curves (0 % and 10 % v_np), evaluate on the 10
paper validation curves (5 % v_np at -20/23/50/60 C dry+sat, plus 0 %/10 % at
50 C sat). Evaluated **only** for candidates promoted by Layer A (Stage 4)
and for the frozen finalists. Trial-by-trial tuning against Layer B is
forbidden; every Layer-B evaluation is logged in
`reports/optimization_trials.csv` with `benchmark_eval=true` so the total
count of benchmark exposures is auditable.

## Layer C — robustness and extrapolation diagnostics (reported, not scored)

For finalists: leave-one-temperature-out (from the LOCO suite),
leave-one-condition-out, unseen v_np (loco_vnp_10 — expected weak, reported),
re-discretization at 250/500/1000/2000 steps, irregular-timestep evaluation,
synthetic strain noise (sigma = 0.005/0.02 normalized), truncated histories,
closed-loop/stateful rollout stability, >= 3 seeds (5 for the final winner if
budget allows).

## Final model categories

1. `best_accuracy_model` — lowest validated Score_MAE subject to: passes all
   tests, no leakage, finite gradients, stable rollouts, reproducible across
   seeds, thermodynamic behaviour not materially worse than B1.
2. `best_strict_thermo_model` — most accurate model with D >= 0 by
   construction (or demonstrably zero violations within numerical tolerance).

## Replacement rule (incumbent: B1 tuned baseline)

A candidate replaces the incumbent only if ALL hold: >= 1.0 % better mean
CV3 score or statistically credible across seeds; worst-condition MAE not
materially worse (> 10 % regression requires explicit justification); tests
pass; no leakage; finite gradients + stable closed-loop rollout; saves and
reloads to identical predictions; passes the inference smoke test;
robustness not materially worsened without documented trade-off. Ties go to
the simpler/more robust model.

## Stopping policy

See `reports/optimization_budget.md` for the CPU-adjusted budget. Plateau
rules: stop when (a) budget exhausted, or (b) 25 consecutive valid trials
< 0.5 % improvement of the incumbent inner score, or (c) three consecutive
batches < 1.0 % improvement, or (d) remaining hypotheses unsupported by
residual analysis, or (e) improvements smaller than seed variance.

## Amendments

(none)
