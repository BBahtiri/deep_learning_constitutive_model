"""Phase 8: freeze finalists, retrain from scratch on the paper split
(>=3 seeds), evaluate the locked benchmark + robustness, and emit the final
machine-readable comparison files.

Finalists are defined in FINALISTS below (name -> base config + overrides).
Usage:
    python scripts/run_final_evaluation.py [--only name1,name2] [--seeds 42,7,123]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# name -> (config file, overrides list). Populated at finalization time.
FINALISTS: dict = {
    "B1_incumbent": ("tuned_baseline.yaml", []),
    # winner candidates are appended by --extra "name=cfg.yaml;ov1;ov2"
}


def train_eval(name, cfgfile, overrides, seed, robustness):
    import train as train_script
    from evaluate import evaluate_run

    # resume: reuse a completed identical run (training + evaluation done)
    pattern = os.path.join(REPO, "experiments", f"*final_{name}_s{seed}")
    for prev in sorted(glob.glob(pattern), reverse=True):
        metrics = os.path.join(prev, "evaluation", "metrics.json")
        if os.path.exists(os.path.join(prev, "train_summary.json")):
            if os.path.exists(metrics):
                with open(metrics, encoding="utf-8") as f:
                    res = json.load(f)
                if robustness and "robustness" not in res:
                    res = evaluate_run(prev, robustness=True)
                print(f"[resume] reusing {prev}")
                return prev, res
            return prev, evaluate_run(prev, robustness=robustness)

    outdir = train_script.main([
        "--config", os.path.join(REPO, "configs", cfgfile),
        "--override", *overrides, f"seed={seed}",
        "--tag", f"final_{name}_s{seed}"])
    res = evaluate_run(outdir, robustness=robustness)
    return outdir, res


def main():
    import numpy as np
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--seeds", default="42,7,123")
    ap.add_argument("--extra", nargs="*", default=[],
                    help='name=cfg.yaml;override1;override2')
    args = ap.parse_args()
    for spec in args.extra:
        name, rest = spec.split("=", 1)
        parts = rest.split(";")
        FINALISTS[name] = (parts[0], [p for p in parts[1:] if p])
    names = list(FINALISTS)
    if args.only:
        names = [n for n in names if n in set(args.only.split(","))]
    seeds = [int(s) for s in args.seeds.split(",")]

    rows, per_cond_rows, rob_rows, thermo_rows = [], [], [], []
    for name in names:
        cfgfile, overrides = FINALISTS[name]
        seed_scores, worst, runs = [], [], []
        for k, seed in enumerate(seeds):
            t0 = time.time()
            outdir, res = train_eval(name, cfgfile, overrides, seed,
                                     robustness=(k == 0))
            runs.append(outdir)
            v = res["val"]
            seed_scores.append(v["MAE"])
            pc = pd.read_csv(os.path.join(outdir, "evaluation",
                                          "val_per_curve.csv"))
            worst.append(float(pc.MAE.max()))
            pc["model"], pc["seed"] = name, seed
            per_cond_rows.append(pc)
            thermo_rows.append({"model": name, "seed": seed,
                                "neg_D_fraction": v["neg_D_fraction"],
                                "min_D": v["min_D"],
                                "neg_D_mean_violation": v.get("neg_D_mean_violation"),
                                "neg_psi_fraction": v["neg_psi_fraction"],
                                "min_psi_hat": v["min_psi_hat"],
                                "psi_ref_max_abs": v["psi_ref_max_abs"]})
            if k == 0 and "robustness" in res:
                rob_rows.append({"model": name, **res["robustness"]})
            if k == 0:
                first = {"R2": v["R2_mean"], "RMSE": v["RMSE"],
                         "relL2": v["relL2_mean"],
                         "peak_stress_MAE": v["peak_stress_MAE"],
                         "hyst_area_rel_err": v["hyst_area_rel_err"],
                         "residual_strain_MAE": v["residual_strain_MAE"],
                         "runtime_min": (time.time() - t0) / 60}
        import tensorflow as tf  # parameter count of the last run's model
        from pidl.inference import ConstitutiveSurrogate
        surro = ConstitutiveSurrogate.from_run(runs[0])
        n_params = int(sum(int(np.prod(v.shape))
                           for v in surro.model.trainable_variables))
        ckpt_kb = os.path.getsize(os.path.join(runs[0], "weights_best.h5")) // 1024
        bench = surro.benchmark(T=1000, B=10, repeats=3)
        rows.append({
            "model": name, "config": cfgfile, "overrides": " ".join(overrides),
            "score_MAE_mean": float(np.mean(seed_scores)),
            "score_MAE_median": float(np.median(seed_scores)),
            "score_MAE_std": float(np.std(seed_scores)),
            "seed_scores": json.dumps([round(s, 4) for s in seed_scores]),
            "worst_condition_MAE_mean": float(np.mean(worst)),
            **first,
            "n_params": n_params, "ckpt_kb": ckpt_kb,
            "inference_us_per_step": bench["us_per_step_per_curve"],
            "runs": json.dumps([os.path.relpath(r, REPO) for r in runs]),
        })

    out = os.path.join(REPO, "reports")
    pd.DataFrame(rows).to_csv(os.path.join(out, "final_model_comparison.csv"),
                              index=False)
    with open(os.path.join(out, "final_model_comparison.json"), "w") as f:
        json.dump(rows, f, indent=1)
    pd.concat(per_cond_rows).to_csv(
        os.path.join(out, "final_per_condition_metrics.csv"), index=False)
    pd.DataFrame(rob_rows).to_csv(
        os.path.join(out, "final_robustness_metrics.csv"), index=False)
    pd.DataFrame(thermo_rows).to_csv(
        os.path.join(out, "final_thermodynamic_metrics.csv"), index=False)
    print(pd.DataFrame(rows)[["model", "score_MAE_mean", "score_MAE_std",
                              "worst_condition_MAE_mean"]].to_string())


if __name__ == "__main__":
    main()
