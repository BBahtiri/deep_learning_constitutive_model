"""Staged accuracy-optimization loop (Layer A only; see
docs/optimization_protocol.md and reports/optimization_budget.md).

Stages:
  --mode reference            incumbent B1 scores on F23 (stage-1 budget) and
                              CV3 (stage-2 budget) - the bars to beat
  --mode screen --trials N    Optuna TPE Stage-1 screening on fold F23
  --mode promote --top K      Stage-2: CV3 full budget (seed 42) for the K
                              best distinct screened configs
  --mode confirm --names a,b  Stage-3: extra seeds (7, 123) on CV3
  --mode progress             rewrite reports/optimization_progress.md

Every run is appended to reports/optimization_trials.csv (and .json) with
trial id, hypothesis tags, family, config, seed, git commit, runtime, score,
status, failure reason, artifact paths and promotion decision. The paper
benchmark (Layer B) is NEVER touched here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAIN_FILES = {
    "epoxy_1_1_1": -20, "epoxy_1_1_2": 23, "epoxy_1_1_4": 60,
    "epoxy_1_2_1": -20, "epoxy_1_2_2": 23, "epoxy_1_2_4": 60,
    "epoxy_3_1_1": -20, "epoxy_3_1_2": 23, "epoxy_3_1_4": 60,
    "epoxy_3_2_1": -20, "epoxy_3_2_2": 23, "epoxy_3_2_4": 60,
}
FOLDS = {
    "F23": [n for n, t in TRAIN_FILES.items() if t == 23],
    "Fm20": [n for n, t in TRAIN_FILES.items() if t == -20],
    "F60": [n for n, t in TRAIN_FILES.items() if t == 60],
}
TRIALS_CSV = os.path.join(REPO, "reports", "optimization_trials.csv")
TRIALS_JSON = os.path.join(REPO, "reports", "optimization_trials.json")
BASE_CONFIG = os.path.join(REPO, "configs", "tuned_baseline.yaml")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO).decode().strip()
    except Exception:
        return "unknown"


def hypothesis_tags(params: dict) -> str:
    tags = []
    if params.get("model.rnn") == "expint":
        tags.append("H5_expint")
    if params.get("model.temp_rep", "normalized") != "normalized":
        tags.append("H2_invT")
    if params.get("training.unloading_weight", 1.0) != 1.0:
        tags.append("H3_unload")
    if params.get("training.cycle_ramp", 0.0) != 0.0:
        tags.append("H4_ramp")
    if params.get("model.learned_z0"):
        tags.append("H6_z0")
    if params.get("model.z_l2", 0.0):
        tags.append("H1_zreg")
    return "+".join(tags) or "base_variation"


def log_row(row: dict):
    import pandas as pd

    os.makedirs(os.path.dirname(TRIALS_CSV), exist_ok=True)
    rows = []
    if os.path.exists(TRIALS_JSON):
        with open(TRIALS_JSON, encoding="utf-8") as f:
            rows = json.load(f)
    rows.append(row)
    with open(TRIALS_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, default=str)
    pd.DataFrame(rows).to_csv(TRIALS_CSV, index=False)


def run_fold(overrides: list, fold: str, seed: int, budget: dict, tag: str):
    """One training run on an inner fold; returns (score_MPa, outdir)."""
    import train as train_script

    val_names = FOLDS[fold]
    train_names = [n for n in TRAIN_FILES if n not in val_names]
    outdir = train_script.main([
        "--config", BASE_CONFIG,
        "--override", *overrides,
        f"training.epochs={budget['epochs']}",
        f"training.patience={budget['patience']}", f"seed={seed}",
        "--tag", tag,
        "--train-names", ",".join(train_names),
        "--val-names", ",".join(val_names)])
    with open(os.path.join(outdir, "train_summary.json")) as f:
        s = json.load(f)
    return float(s["best_val_MAE_MPa"]), outdir


def params_to_overrides(params: dict) -> list:
    return [f"{k}={json.dumps(v) if isinstance(v, bool) else v}"
            for k, v in params.items()]


def load_space():
    import yaml

    with open(os.path.join(REPO, "configs", "search_space.yaml")) as f:
        return yaml.safe_load(f)


def suggest(trial, space):
    params = {}
    for key, spec in space["space"].items():
        if spec["type"] == "categorical":
            params[key] = trial.suggest_categorical(key, spec["choices"])
        elif spec["type"] == "float":
            params[key] = trial.suggest_float(key, spec["low"], spec["high"],
                                              log=spec.get("log", False))
    return params


# ---------------------------------------------------------------------------

def mode_reference(space):
    for stage, budget, folds in (("stage1", space["stage1"], ["F23"]),
                                 ("stage2", space["stage2"], list(FOLDS))):
        scores = {}
        t0 = time.time()
        for fold in folds:
            score, outdir = run_fold([], fold, 42, budget,
                                     f"ref_B1_{stage}_{fold}")
            scores[fold] = score
        cv = sum(scores.values()) / len(scores)
        log_row({"trial_id": f"ref_B1_{stage}", "stage": stage,
                 "hypothesis": "incumbent", "family": "lstm_B1",
                 "params": "{}", "seed": 42, "commit": git_commit(),
                 "runtime_min": (time.time() - t0) / 60,
                 "score_MPa": cv, "fold_scores": json.dumps(scores),
                 "status": "ok", "promoted": "incumbent",
                 "benchmark_eval": False})
        print(f"[reference {stage}] B1 score = {cv:.3f} MPa ({scores})")


def mode_screen(space, n_trials):
    import optuna

    storage = f"sqlite:///{os.path.join(REPO, 'reports', 'mae_opt_study.db')}"
    study = optuna.create_study(study_name="mae_opt_stage1", storage=storage,
                                load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))

    def objective(trial):
        params = suggest(trial, space)
        t0 = time.time()
        row = {"trial_id": f"t{trial.number}", "stage": "stage1",
               "hypothesis": hypothesis_tags(params), "family": params["model.rnn"],
               "params": json.dumps(params), "seed": 42,
               "commit": git_commit(), "benchmark_eval": False}
        try:
            score, outdir = run_fold(params_to_overrides(params), "F23", 42,
                                     space["stage1"], f"s1_t{trial.number}")
            row.update(score_MPa=score, status="ok",
                       checkpoint=os.path.relpath(
                           os.path.join(outdir, "weights_best.h5"), REPO),
                       scaler=os.path.relpath(
                           os.path.join(outdir, "feature_scaler.json"), REPO))
        except Exception as exc:  # noqa: BLE001
            row.update(score_MPa=float("nan"), status="failed",
                       failure=str(exc)[:300])
            score = float("inf")
        row["runtime_min"] = (time.time() - t0) / 60
        row["promoted"] = ""
        log_row(row)
        if not (score < float("inf")):
            raise optuna.TrialPruned()
        return score

    study.optimize(objective, n_trials=n_trials)
    print("best:", study.best_value, study.best_params)


def distinct_top(study, k):
    seen, out = set(), []
    for t in sorted([t for t in study.trials if t.value is not None],
                    key=lambda t: t.value):
        key = json.dumps(t.params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(t)
        if len(out) >= k:
            break
    return out


def mode_promote(space, top_k):
    import optuna

    storage = f"sqlite:///{os.path.join(REPO, 'reports', 'mae_opt_study.db')}"
    study = optuna.load_study(study_name="mae_opt_stage1", storage=storage)
    done = set()
    if os.path.exists(TRIALS_JSON):
        with open(TRIALS_JSON, encoding="utf-8") as f:
            done = {r["trial_id"] for r in json.load(f)
                    if r.get("status") == "ok"}
    for t in distinct_top(study, top_k):
        if f"t{t.number}_s2" in done:
            print(f"--- skipping t{t.number} (stage2 done)")
            continue
        params = t.params
        t0 = time.time()
        scores = {}
        try:
            for fold in FOLDS:
                score, outdir = run_fold(params_to_overrides(params), fold,
                                         42, space["stage2"],
                                         f"s2_t{t.number}_{fold}")
                scores[fold] = score
            cv = sum(scores.values()) / len(scores)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            cv, status = float("nan"), f"failed: {str(exc)[:200]}"
        log_row({"trial_id": f"t{t.number}_s2", "stage": "stage2",
                 "hypothesis": hypothesis_tags(params),
                 "family": params["model.rnn"], "params": json.dumps(params),
                 "seed": 42, "commit": git_commit(),
                 "runtime_min": (time.time() - t0) / 60, "score_MPa": cv,
                 "fold_scores": json.dumps(scores), "status": status,
                 "promoted": "stage2", "benchmark_eval": False})
        print(f"[stage2] t{t.number}: CV3 = {cv:.3f} ({scores})")


def mode_confirm(space, trial_numbers):
    import optuna

    storage = f"sqlite:///{os.path.join(REPO, 'reports', 'mae_opt_study.db')}"
    study = optuna.load_study(study_name="mae_opt_stage1", storage=storage)
    by_num = {t.number: t for t in study.trials}
    for num in trial_numbers:
        params = by_num[int(num)].params
        for seed in space["stage3_seeds"][1:]:  # 42 already done in stage2
            t0 = time.time()
            scores = {}
            try:
                for fold in FOLDS:
                    score, _ = run_fold(params_to_overrides(params), fold,
                                        seed, space["stage2"],
                                        f"s3_t{num}_{fold}_s{seed}")
                    scores[fold] = score
                cv = sum(scores.values()) / len(scores)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                cv, status = float("nan"), f"failed: {str(exc)[:200]}"
            log_row({"trial_id": f"t{num}_s3_seed{seed}", "stage": "stage3",
                     "hypothesis": hypothesis_tags(params),
                     "family": params["model.rnn"],
                     "params": json.dumps(params), "seed": seed,
                     "commit": git_commit(),
                     "runtime_min": (time.time() - t0) / 60,
                     "score_MPa": cv, "fold_scores": json.dumps(scores),
                     "status": status, "promoted": "stage3",
                     "benchmark_eval": False})
            print(f"[stage3] t{num} seed {seed}: CV3 = {cv:.3f}")


def mode_progress():
    import pandas as pd

    df = pd.read_csv(TRIALS_CSV)
    s1 = df[(df.stage == "stage1") & (df.status == "ok")].copy()
    s1 = s1.sort_values("trial_id", key=lambda s: s.str.extract(
        r"t(\d+)", expand=False).astype(float))
    ref = df[df.trial_id == "ref_B1_stage1"]["score_MPa"]
    ref1 = float(ref.iloc[0]) if len(ref) else float("nan")
    best, hist, no_improve = float("inf"), [], 0
    for _, r in s1.iterrows():
        if r.score_MPa < best * 0.995:
            best, no_improve = r.score_MPa, 0
        else:
            no_improve += 1
        hist.append((r.trial_id, r.score_MPa, best, no_improve))
    md = ["# Optimization progress\n",
          f"- Stage-1 reference (B1, fold F23): **{ref1:.3f} MPa**",
          f"- valid stage-1 trials: {len(s1)}; failed: "
          f"{len(df[(df.stage == 'stage1') & (df.status != 'ok')])}",
          f"- best stage-1 score: **{s1.score_MPa.min():.3f} MPa**"
          if len(s1) else "",
          f"- consecutive non-improving (<0.5%) trials at end: "
          f"{hist[-1][3] if hist else 0} (plateau rule: 25)\n",
          "## Stage-2/3 results\n"]
    for stage in ("stage2", "stage3"):
        sub = df[df.stage == stage]
        if len(sub):
            md.append(sub[["trial_id", "hypothesis", "family", "score_MPa",
                           "fold_scores", "seed", "status"]]
                      .to_markdown(index=False))
            md.append("")
    md.append("\n## Stage-1 trial history\n")
    md.append(s1[["trial_id", "hypothesis", "family", "score_MPa",
                  "runtime_min"]].round(3).to_markdown(index=False))
    with open(os.path.join(REPO, "reports", "optimization_progress.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"stage1 best {s1.score_MPa.min():.3f} vs ref {ref1:.3f}; "
          f"end no-improve streak {hist[-1][3] if hist else 0}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["reference", "screen", "promote", "confirm",
                             "progress"])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--names", default="")
    args = ap.parse_args()
    space = load_space()
    if args.mode == "reference":
        mode_reference(space)
    elif args.mode == "screen":
        mode_screen(space, args.trials)
    elif args.mode == "promote":
        mode_promote(space, args.top)
    elif args.mode == "confirm":
        mode_confirm(space, args.names.split(","))
    elif args.mode == "progress":
        mode_progress()


if __name__ == "__main__":
    main()
