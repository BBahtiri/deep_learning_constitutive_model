"""Evaluate a trained run directory: metrics, thermodynamic diagnostics,
robustness tests, and plots.

Usage:
    python scripts/evaluate.py --run experiments/<dir> [--robustness]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np


def load_run(run_dir):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from train import build_model

    from pidl.training import prepare_data
    from pidl.utils import set_seeds

    with open(os.path.join(run_dir, "config_resolved.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(run_dir, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    set_seeds(int(cfg.get("seed", 42)))
    bundle = prepare_data(cfg, os.path.join(REPO, cfg["data"]["train_dir"]),
                          os.path.join(REPO, cfg["data"]["val_dir"]),
                          train_names=split["train"], val_names=split["val"])
    model = build_model(cfg, bundle.consts)
    inputs = {k: bundle.val["x" if k == "x" else k][:1] for k in ("x", "lam")}
    _ = model(inputs)  # build
    model.load_weights(os.path.join(run_dir, "weights_best.h5"))
    return cfg, bundle, model


def forward_numpy(model, tensors):
    out = model({"x": tensors["x"], "lam": tensors["lam"]}, training=False)
    return {k: np.asarray(v) for k, v in out.items()}


def evaluate_run(run_dir, robustness=False, seq_len_override=None):
    import pandas as pd
    import tensorflow as tf

    from pidl.evaluation import (evaluate_split, grouped_errors,
                                 plot_condition_heatmap, plot_curves,
                                 plot_loss_history, plot_overview, plot_thermo)
    from pidl.training import prepare_data

    cfg, bundle, model = load_run(run_dir)
    eval_dir = os.path.join(run_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    results = {}
    for split in ("train", "val"):
        tens = bundle[split]
        ds = bundle[f"{split}_ds"]
        out = forward_numpy(model, tens)
        sig = out["sigma"][..., 0]
        agg, per_curve, cyc = evaluate_split(ds, sig, out)
        results[split] = agg
        per_curve.to_csv(os.path.join(eval_dir, f"{split}_per_curve.csv"),
                         index=False)
        cyc.to_csv(os.path.join(eval_dir, f"{split}_cycles.csv"), index=False)
        grouped_errors(per_curve).to_csv(
            os.path.join(eval_dir, f"{split}_grouped.csv"))
        plot_curves(ds, sig, os.path.join(eval_dir, "curves"), prefix=split)
        plot_overview(ds, sig, eval_dir, prefix=split)
        plot_thermo(out, ds, eval_dir, prefix=split)
        plot_condition_heatmap(per_curve, eval_dir, prefix=split)
        np.savez_compressed(os.path.join(eval_dir, f"{split}_outputs.npz"),
                            sigma_pred=sig, **{k: out[k] for k in
                                               ("psi", "D", "z")})
    hist = os.path.join(run_dir, "history.csv")
    if os.path.exists(hist):
        plot_loss_history(hist, eval_dir)

    # ---- robustness (split protocol C) ----------------------------------
    if robustness:
        rob = {}
        x = bundle.val["x"]
        lam = bundle.val["lam"]
        ds = bundle.val_ds

        def mae_of(xx, ll):
            out = model({"x": xx, "lam": ll}, training=False)
            return float(np.mean(np.abs(np.asarray(out["sigma"])[..., 0]
                                        - ds.sigma)))

        base = mae_of(x, lam)
        rob["baseline_MAE"] = base
        # (a) measurement noise on the strain channel (1% of C range)
        for noise in (0.005, 0.02):
            rng = np.random.default_rng(0)
            xn = np.asarray(x).copy()
            xn[..., 0] += rng.normal(0, noise, xn[..., 0].shape)
            rob[f"noise_C_{noise}_MAE"] = mae_of(
                tf.constant(xn, tf.float32), lam)
        # (b) truncated histories (first half)
        T = int(np.asarray(x).shape[1]) // 2
        out = model({"x": x[:, :T], "lam": lam[:, :T]}, training=False)
        rob["truncated_half_MAE"] = float(np.mean(np.abs(
            np.asarray(out["sigma"])[..., 0] - ds.sigma[:, :T])))
        # (c) different discretization: re-prepare data at other seq_len
        for sl in (500, 2000):
            cfg2 = json.loads(json.dumps(cfg))
            cfg2["data"]["seq_len"] = sl
            b2 = prepare_data(cfg2,
                              os.path.join(REPO, cfg["data"]["train_dir"]),
                              os.path.join(REPO, cfg["data"]["val_dir"]))
            # reuse the ORIGINAL scalers (operational setting)
            xv = b2.val_ds.x.copy()
            xv = bundle.scaler.transform(xv)
            out = model({"x": tf.constant(xv, tf.float32),
                         "lam": tf.constant(b2.val_ds.lam[..., None],
                                            tf.float32)}, training=False)
            rob[f"seqlen_{sl}_MAE"] = float(np.mean(np.abs(
                np.asarray(out["sigma"])[..., 0] - b2.val_ds.sigma)))
        results["robustness"] = rob

    with open(os.path.join(eval_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--robustness", action="store_true")
    args = ap.parse_args()
    evaluate_run(args.run, robustness=args.robustness)
