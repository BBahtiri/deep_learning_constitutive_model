"""Compact Optuna hyperparameter study for the repaired baseline.

IMPORTANT: tuning never sees the paper's validation set (the final
benchmark). The objective is an INNER grouped split of the 12 training
curves: train on {-20, 60} C (8 curves), validate on 23 C (4 curves) -
a temperature-interpolation task aligned with the target problem.

Each trial saves config, seed, runtime, losses and status to
reports/hpo_trials.csv; the study database is reports/hpo_study.db
(resumable). The best configuration is printed and saved to
reports/hpo_best.json; retrain it on the full training set with
scripts/train.py and evaluate on the paper split for final numbers.

Usage:
    python scripts/run_hpo.py --trials 12 [--epochs 700]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

INNER_TRAIN = ["epoxy_1_1_1", "epoxy_1_1_4", "epoxy_1_2_1", "epoxy_1_2_4",
               "epoxy_3_1_1", "epoxy_3_1_4", "epoxy_3_2_1", "epoxy_3_2_4"]
INNER_VAL = ["epoxy_1_1_2", "epoxy_1_2_2", "epoxy_3_1_2", "epoxy_3_2_2"]


def objective_factory(epochs):
    import train as train_script

    def objective(trial):
        import optuna

        overrides = [
            f"training.epochs={epochs}",
            f"training.patience={max(150, epochs // 4)}",
            f"model.rnn={trial.suggest_categorical('rnn', ['lstm', 'gru'])}",
            f"model.rnn_units={trial.suggest_int('rnn_units', 16, 48, step=8)}",
            f"model.n_internal={trial.suggest_int('n_internal', 2, 12)}",
            f"model.energy_hidden={trial.suggest_int('energy_hidden', 16, 48, step=8)}",
            f"model.condition_energy={trial.suggest_categorical('condition_energy', [True, False])}",
            f"training.learning_rate={trial.suggest_float('lr', 1e-4, 2e-3, log=True)}",
            f"training.loss={trial.suggest_categorical('loss', ['mae', 'huber'])}",
            f"training.curve_weighting={trial.suggest_categorical('curve_weighting', ['none', 'inv_peak'])}",
            f"training.clipnorm={trial.suggest_float('clipnorm', 0.5, 2.0)}",
            f"seed={trial.suggest_categorical('seed', [42])}",
        ]
        t0 = time.time()
        try:
            outdir = train_script.main([
                "--config", os.path.join(REPO, "configs", "baseline.yaml"),
                "--override", *overrides,
                "--tag", f"hpo_t{trial.number}",
                "--train-names", ",".join(INNER_TRAIN),
                "--val-names", ",".join(INNER_VAL)])
            with open(os.path.join(outdir, "train_summary.json")) as f:
                s = json.load(f)
            value = float(s["best_val_loss_sigma"])
            trial.set_user_attr("outdir", os.path.relpath(outdir, REPO))
        except Exception as exc:  # noqa: BLE001
            trial.set_user_attr("failure", str(exc))
            raise optuna.TrialPruned(f"failed: {exc}")
        finally:
            trial.set_user_attr("runtime_min", (time.time() - t0) / 60)
        return value

    return objective


def main():
    import optuna
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=700)
    args = ap.parse_args()

    os.makedirs(os.path.join(REPO, "reports"), exist_ok=True)
    storage = f"sqlite:///{os.path.join(REPO, 'reports', 'hpo_study.db')}"
    study = optuna.create_study(
        study_name="pidl_baseline_inner", storage=storage,
        load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective_factory(args.epochs), n_trials=args.trials,
                   catch=())

    rows = []
    for t in study.trials:
        rows.append({"number": t.number, "state": str(t.state),
                     "value": t.value, **t.params, **t.user_attrs})
    pd.DataFrame(rows).to_csv(os.path.join(REPO, "reports", "hpo_trials.csv"),
                              index=False)
    best = {"value": study.best_value, "params": study.best_params}
    with open(os.path.join(REPO, "reports", "hpo_best.json"), "w") as f:
        json.dump(best, f, indent=2)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
