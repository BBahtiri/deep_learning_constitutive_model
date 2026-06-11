# Reference reproduction: B1 tuned baseline

Phase 1 of the mae-optimization campaign (branch `mae-optimization`, started
from `repaired` @ `b0fbfb5`).

## Environment

- Hardware: Intel Core Ultra 7 258V, 8 logical cores, 31.5 GB RAM, no GPU
- OS: Windows 11 Pro 10.0.26200
- Python 3.10.19 (conda env `electro-fracture`), TensorFlow 2.15.1 CPU,
  numpy 1.26.4, scipy 1.15.3 (full pins: requirements.txt)

## Commands

```bash
git checkout -b mae-optimization b0fbfb5
python -m pytest tests -q                              # 33 passed (now 39 with new tests)
python scripts/train.py --config configs/tuned_baseline.yaml --override seed=42  --tag B1_repro_s42
python scripts/train.py --config configs/tuned_baseline.yaml --override seed=7   --tag B1_repro_s7
python scripts/train.py --config configs/tuned_baseline.yaml --override seed=123 --tag B1_repro_s123
python scripts/evaluate.py --run experiments/<dir> --robustness
```

## Results vs the previous campaign

best normalized val loss (timestep-pooled MAE / s_sigma, s_sigma = 78.529 MPa):

| seed | previous campaign | reproduction | match |
|---|---|---|---|
| 42  | 0.04530993476510048 | 0.04530993476510048 | **bit-identical** |
| 7   | 0.05865395441651344 | 0.05865395441651344 | **bit-identical** |
| 123 | 0.05319925397634506 | 0.05319925397634506 | **bit-identical** |

Condition-balanced validation MAE (mean of per-curve MAE, paper split):
3.558 / 4.606 / 4.178 MPa (seeds 42/7/123), mean 4.11 +- 0.43 MPa - matching
the reported reference exactly. Runtime: 2.5-6.5 min per run.

Reproducibility of artifacts: checkpoints (`weights_best.h5`), scalers
(`feature_scaler.json`, `target_scale.json`), resolved configs and split
files are written per run; `scripts/evaluate.py` reloads them and reproduces
identical predictions (verified in the repair campaign's smoke test and again
here; covered by `tests/test_checkpoint_reload.py` from Phase 7 onward).

Closed-loop/no-label inference: the model consumes only (C, dt, v_np, w,
theta) - no stress feedback exists in Config A, so rollout inference cannot
access labels by construction (tests/test_no_leakage.py).

Robustness suite (seed 42, from evaluation/metrics.json): noise sigma=0.005 ->
3.57 MPa, sigma=0.02 -> 3.70 MPa, truncated half -> 2.88 MPa,
re-discretization 500 -> 13.82 MPa, 2000 -> 12.12 MPa (the known weakness).

## Deviations

None. The B1 reference is fully reproducible (deterministic seeded CPU
training). Optimization may proceed.
