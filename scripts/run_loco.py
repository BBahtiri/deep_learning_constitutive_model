"""Split protocol B - leave-one-condition-out (grouped) generalization tests.

All splits are at the level of whole experiment files (never timesteps).
Training pool: the 12 paper training files; the held-out group is validated.

Usage:
    python scripts/run_loco.py            # all splits
    python scripts/run_loco.py --only loco_temp_23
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

TRAIN_FILES = {
    # name: (vnp, w, theta)
    "epoxy_1_1_1": (0, 0, -20), "epoxy_1_1_2": (0, 0, 23), "epoxy_1_1_4": (0, 0, 60),
    "epoxy_1_2_1": (0, 1, -20), "epoxy_1_2_2": (0, 1, 23), "epoxy_1_2_4": (0, 1, 60),
    "epoxy_3_1_1": (10, 0, -20), "epoxy_3_1_2": (10, 0, 23), "epoxy_3_1_4": (10, 0, 60),
    "epoxy_3_2_1": (10, 1, -20), "epoxy_3_2_2": (10, 1, 23), "epoxy_3_2_4": (10, 1, 60),
}


def split(pred):
    val = [n for n, c in TRAIN_FILES.items() if pred(c)]
    train = [n for n in TRAIN_FILES if n not in val]
    return train, val


SPLITS = {
    # unseen temperature (interpolation): hold out all 23 C curves
    "loco_temp_23": split(lambda c: c[2] == 23),
    # unseen temperature (extrapolation): hold out -20 C
    "loco_temp_m20": split(lambda c: c[2] == -20),
    # unseen moisture state: train dry, validate saturated
    "loco_moisture_sat": split(lambda c: c[1] == 1),
    # unseen nanoparticle fraction: train 0 %, validate 10 %
    "loco_vnp_10": split(lambda c: c[0] == 10),
    # unseen combination: hold out (60 C, saturated) only
    "loco_combo_60_sat": split(lambda c: c[1] == 1 and c[2] == 60),
}

OVR = ["training.epochs=1200", "training.patience=250"]


def main():
    import pandas as pd

    import train as train_script
    from evaluate import evaluate_run

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--results", default=os.path.join(REPO, "reports",
                                                      "loco_results.csv"))
    args = ap.parse_args()

    names = [args.only] if args.only else list(SPLITS)
    done = set()
    if os.path.exists(args.results):
        done = set(pd.read_csv(args.results)["name"])
    for name in names:
        if name in done:
            print(f"--- skipping {name} (done)")
            continue
        train_names, val_names = SPLITS[name]
        t0 = time.time()
        row = {"name": name, "n_train": len(train_names),
               "held_out": ",".join(val_names)}
        try:
            outdir = train_script.main([
                "--config", os.path.join(REPO, "configs", "baseline.yaml"),
                "--override", *OVR, "--tag", name,
                "--train-names", ",".join(train_names),
                "--val-names", ",".join(val_names)])
            res = evaluate_run(outdir)
            row.update(status="ok", outdir=os.path.relpath(outdir, REPO),
                       val_MAE=res["val"]["MAE"], val_R2=res["val"]["R2_mean"],
                       val_relL2=res["val"]["relL2_mean"],
                       val_negD_frac=res["val"]["neg_D_fraction"])
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            row["status"] = f"FAILED: {exc}"
        row["runtime_min"] = (time.time() - t0) / 60
        header = not os.path.exists(args.results)
        pd.DataFrame([row]).to_csv(args.results, mode="a", header=header,
                                   index=False)
        print(f"=== {name}: {row.get('val_MAE', 'n/a')} MPa "
              f"({row['runtime_min']:.1f} min)")


if __name__ == "__main__":
    main()
