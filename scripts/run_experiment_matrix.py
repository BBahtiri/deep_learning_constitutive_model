"""Run the ablation / comparison experiment matrix sequentially (CPU).

Each entry trains one configuration (shortened budget for ablations),
evaluates it, and appends to reports/experiment_matrix.csv.

Usage:
    python scripts/run_experiment_matrix.py                # all pending
    python scripts/run_experiment_matrix.py --only A2_no_temperature,A9_gru
    python scripts/run_experiment_matrix.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ABL = ["training.epochs=1200", "training.patience=250"]  # ablation budget

# name -> (config file, overrides). Order: cheap ablations first so partial
# completion still yields the science; heavy models (GSM trace ~11 min) last.
MATRIX = {
    # --- main models (full budget; M1 usually pre-seeded as done) -----------
    "M1_baseline_full": ("baseline.yaml", []),
    # --- ablations on the repaired baseline (reduced budget) ----------------
    "A1_legacy_semantics": ("baseline.yaml", ABL + [
        "data.strain_transform=engineering", "data.dt_mode=mean",
        "model.use_temperature=false", "model.energy=mlp",
        "training.adaptive_beta=false", "training.beta0=10.0",
        "training.curve_weighting=none"]),
    "A2_no_temperature": ("baseline.yaml", ABL + ["model.use_temperature=false"]),
    "A3_no_measure_conversion_pk2": ("baseline.yaml", ABL + ["model.stress_measure=pk2"]),
    "A4_mean_dt": ("baseline.yaml", ABL + ["data.dt_mode=mean"]),
    "A5_engineering_strain": ("baseline.yaml", ABL + ["data.strain_transform=engineering"]),
    "A6_fixed_beta": ("baseline.yaml", ABL + ["training.adaptive_beta=false",
                                              "training.beta0=10.0"]),
    "A7_env_only_evolution": ("baseline.yaml", ABL + ["model.condition_energy=false"]),
    "A8_one_internal_variable": ("baseline.yaml", ABL + ["model.n_internal=1"]),
    "A8b_four_internal_variables": ("baseline.yaml", ABL + ["model.n_internal=4"]),
    "A9_gru": ("baseline.yaml", ABL + ["model.rnn=gru"]),
    "A10_mlp_energy_no_convexity": ("baseline.yaml", ABL + ["model.energy=mlp"]),
    "A11_plain_mae_no_curve_weights": ("baseline.yaml", ABL + [
        "training.curve_weighting=none"]),
    "A11b_huber": ("baseline.yaml", ABL + ["training.loss=huber"]),
    "A12_invariant_inputs": ("baseline.yaml", ABL + [
        "model.energy_inputs=invariants_iso"]),
    # --- seeds (baseline, reduced) -------------------------------------------
    "S1_seed_7": ("baseline.yaml", ABL + ["seed=7"]),
    "S2_seed_123": ("baseline.yaml", ABL + ["seed=123"]),
    # --- heavy runs last ------------------------------------------------------
    "M3_autoregressive_B": ("autoregressive_b.yaml", []),
    "M2_gsm_full": ("improved_gsm.yaml", []),
    # --- GSM branch ablation --------------------------------------------------
    "G1_gsm_1branch": ("improved_gsm.yaml", [
        "model.n_branches=1", "training.epochs=800", "training.patience=200"]),
    "G3_gsm_5branch": ("improved_gsm.yaml", [
        "model.n_branches=5", "training.epochs=800", "training.patience=200"]),
}


def run_one(name, config, overrides, results_csv):
    import pandas as pd

    import train as train_script
    from evaluate import evaluate_run

    t0 = time.time()
    row = {"name": name, "config": config,
           "overrides": " ".join(overrides), "status": "running"}
    try:
        outdir = train_script.main(
            ["--config", os.path.join(REPO, "configs", config),
             "--override", *overrides, "--tag", name] if overrides else
            ["--config", os.path.join(REPO, "configs", config), "--tag", name])
        row["outdir"] = os.path.relpath(outdir, REPO)
        if "autoregressive" in config:
            with open(os.path.join(outdir, "train_summary.json")) as f:
                s = json.load(f)
            row["val_MAE_norm"] = s["best_val_loss_sigma"]
            row["status"] = "ok"
        else:
            res = evaluate_run(outdir)
            row.update({
                "val_MAE": res["val"]["MAE"],
                "val_RMSE": res["val"]["RMSE"],
                "val_R2": res["val"]["R2_mean"],
                "val_relL2": res["val"]["relL2_mean"],
                "val_peak_err": res["val"]["peak_stress_MAE"],
                "val_hyst_rel": res["val"]["hyst_area_rel_err"],
                "val_negD_frac": res["val"]["neg_D_fraction"],
                "val_minD": res["val"]["min_D"],
                "train_MAE": res["train"]["MAE"],
                "status": "ok",
            })
    except Exception as exc:  # noqa: BLE001 - report and continue
        row["status"] = f"FAILED: {exc}"
        traceback.print_exc()
    row["runtime_min"] = (time.time() - t0) / 60.0
    df = pd.DataFrame([row])
    header = not os.path.exists(results_csv)
    df.to_csv(results_csv, mode="a", header=header, index=False)
    print(f"=== {name}: {row['status']} ({row['runtime_min']:.1f} min) ===")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--results", default=os.path.join(
        REPO, "reports", "experiment_matrix.csv"))
    args = ap.parse_args()

    names = list(MATRIX)
    if args.list:
        print("\n".join(names))
        return
    if args.only:
        names = [n for n in names if n in set(args.only.split(","))]
    skip = set(args.skip.split(",")) if args.skip else set()
    done = set()
    if os.path.exists(args.results):
        import pandas as pd
        prev = pd.read_csv(args.results)
        done = set(prev[prev.status == "ok"]["name"])
    for name in names:
        if name in skip or name in done:
            print(f"--- skipping {name} (done/skip)")
            continue
        cfgfile, overrides = MATRIX[name]
        run_one(name, cfgfile, overrides, args.results)


if __name__ == "__main__":
    main()
