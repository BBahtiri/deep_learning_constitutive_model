# Optimization budget (CPU-adjusted)

Hardware: Intel Core Ultra 7 258V, 8 logical cores, 31.5 GB RAM, **no GPU**.
Software: Python 3.10.19, TensorFlow 2.15.1 (CPU), pinned in requirements.txt.

Measured costs (from the repair campaign and Phase-1 reproduction):
- baseline-family training run (seq 1000, early stop): ~2-7 min
- Stage-1 screening run (shortened, 1 fold, 1 seed): ~1.5-3 min
- GSM-family run (graph-unrolled integrator): 30-90 min (trace ~11 min)
- evaluation per run: ~0.5-2 min

The default campaign bounds (120 trials / 48 GPU-hours) are scaled to the
CPU environment as follows:

| bound | default | this campaign |
|---|---|---|
| max total HPO trials | 120 | **60** |
| max promoted full-training candidates | 20 | **10** |
| max deeply evaluated architecture families | 6 | **5** (LSTM-B1, GRU/residual, exp-integrator cell, hybrid GSM, ensemble) |
| max wall-clock optimization | 48 GPU-h | **~8 CPU-hours** of search compute |
| seeds: screening / promoted / final | 1 / >=3 / 5 | 1 / 3 / **>=3 (5 if time permits)** |

Pruning: Optuna MedianPruner on epoch-level inner-val loss; trials with
non-finite losses or >3x incumbent score at the stage budget are stopped.

Plateau rules as in docs/optimization_protocol.md. All bounds are upper
limits — the campaign stops earlier if a plateau rule fires.
