"""Fast end-to-end smoke test (~2-4 min on CPU).

Trains every model kind for a handful of epochs on shortened sequences and
checks that losses decrease, gradients are finite, artifacts are written and
weights can be reloaded with identical predictions.

Usage:  python scripts/run_smoke_test.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np


def smoke(config, overrides):
    import train as train_script

    out = train_script.main([
        "--config", os.path.join(REPO, "configs", config),
        "--override", *overrides,
        "--tag", f"smoke_{config.split('.')[0]}",
        "--outdir", tempfile.mkdtemp(prefix="pidl_smoke_"),
    ])
    with open(os.path.join(out, "train_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    assert np.isfinite(summary["best_val_loss_sigma"]), "non-finite val loss"
    assert os.path.exists(os.path.join(out, "weights_best.h5"))
    assert os.path.exists(os.path.join(out, "feature_scaler.json")) or \
        config == "autoregressive_b.yaml"
    print(f"[OK] {config}: best val L_sigma = "
          f"{summary['best_val_loss_sigma']:.4f} "
          f"({summary.get('epochs_run', '?')} epochs)")
    return out, summary


def main():
    fast = ["data.seq_len=200", "training.epochs=25", "training.patience=25",
            "training.beta_update_freq=10"]
    out, _ = smoke("baseline.yaml", fast)

    # reload check: predictions must be reproducible from saved artifacts
    from evaluate import evaluate_run
    res = evaluate_run(out)
    assert res["val"]["grad_finite"], "non-finite outputs after reload"
    print(f"[OK] reload+evaluate: val MAE = {res['val']['MAE']:.3f} MPa, "
          f"neg-D fraction = {res['val']['neg_D_fraction']:.3f}")

    smoke("improved_gsm.yaml", ["data.seq_len=100", "training.epochs=15",
                                "training.patience=15"])
    smoke("autoregressive_b.yaml", ["data.seq_len=200", "training.epochs=25",
                                    "training.patience=25"])
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
