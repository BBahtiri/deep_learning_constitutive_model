"""Inference smoke test against a real trained run + runtime benchmark.

Usage:
    python scripts/run_inference_smoke_test.py [--run artifacts/B1_tuned_s42]
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(REPO, "artifacts",
                                                  "release",
                                                  "optimized_expint"))
    args = ap.parse_args()

    from pidl.data import load_directory, resample_uniform_time
    from pidl.inference import ConstitutiveSurrogate

    s = ConstitutiveSurrogate.from_run(args.run)
    print(f"loaded {args.run} "
          f"({sum(int(np.prod(v.shape)) for v in s.model.trainable_variables)} params)")

    # real validation curve, label never passed to the surrogate
    exps = load_directory(os.path.join(REPO, "data_experiments_validation"))
    exp = next(e for e in exps if e.name == "epoxy_2_2_2")
    r = resample_uniform_time(exp, 1000)
    dt = float(np.diff(r.time).mean())
    out = s.rollout(r.strain[None, :], dt,
                    [{"vnp": exp.vnp, "w": exp.w, "theta": exp.theta}])
    sigma = out["sigma"][0, :, 0]
    mae = float(np.mean(np.abs(sigma - r.stress)))
    assert np.all(np.isfinite(sigma)), "NaN in inference"
    print(f"rollout MAE on {exp.name}: {mae:.3f} MPa (finite: True)")
    assert mae < 25.0, "implausible inference error - wiring problem?"

    # stateful equivalence on a short window
    s.initialize([{"vnp": exp.vnp, "w": exp.w, "theta": exp.theta}])
    step_sig = [s.step(r.strain[t], dt)["sigma"][0] for t in range(50)]
    diff = float(np.max(np.abs(np.array(step_sig) - sigma[:50])))
    print(f"stateful-vs-rollout max diff over 50 steps: {diff:.5f} MPa")
    assert diff < 0.05, "stateful API diverges from sequence forward pass"

    bench = s.benchmark()
    print("runtime:", {k: round(v, 4) for k, v in bench.items()})
    print("INFERENCE SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
