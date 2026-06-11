"""Final release smoke test: load every registered model, exercise the
inference API, validate artifact hashes, print metadata + pass/fail summary.

Run:  python scripts/run_release_smoke_test.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from pidl.inference import ConstitutiveSurrogate
    from pidl.model_registry import (DEFAULT_MODEL, get_model_info,
                                     resolve_model_artifact)

    results = {}
    # 1. list registered models
    names = ConstitutiveSurrogate.available_models()
    print(f"registered models: {names} (default: {DEFAULT_MODEL})\n")

    conds = [{"vnp": 5.0, "w": 0.0, "theta": 23.0},
             {"vnp": 10.0, "w": 1.0, "theta": 60.0}]
    up = np.linspace(0, 0.02, 30)
    strain = np.stack([np.concatenate([up, up[::-1]]),
                       0.5 * np.concatenate([up, up[::-1]])])

    for name in names:
        checks = {}
        try:
            info = get_model_info(name)
            # 2. load
            s = ConstitutiveSurrogate.from_pretrained(model_name=name)
            checks["load"] = True
            # 8. artifact hashes
            adir = resolve_model_artifact(name)
            hpath = os.path.join(adir, "artifact_hashes.json")
            if os.path.exists(hpath):
                with open(hpath) as f:
                    stored = json.load(f)
                checks["hashes"] = all(
                    sha256(os.path.join(adir, fn)) == hv
                    for fn, hv in stored.items())
            else:
                checks["hashes"] = "no hash file"
            # 4+6. rollout / batch inference (two conditions in one batch)
            out = s.rollout(strain, 0.5, conds)
            checks["rollout_batch"] = True
            # 7. finite outputs
            checks["finite"] = bool(np.all(np.isfinite(out["sigma"]))
                                    and np.all(np.isfinite(out["psi"])))
            # 3+5. one-step inference + reset (repaired_pidl family)
            if s.cfg["model"]["kind"] == "repaired_pidl":
                s.initialize(conds)
                a = s.step(0.001, 0.5)["sigma"]
                s.reset()
                b = s.step(0.001, 0.5)["sigma"]
                checks["step_reset"] = bool(np.allclose(a, b, atol=1e-7))
            else:
                try:
                    s.initialize(conds)
                    s.step(0.001, 0.5)
                    checks["step_reset"] = "guard missing!"
                except NotImplementedError:
                    checks["step_reset"] = "rollout-only (guarded)"
            # 9. reference metadata
            print(f"--- {name}")
            print(f"    {info.display_name}")
            print(f"    reference MAE: "
                  f"{info.reference_metrics['val_MAE_MPa']} MPa | "
                  f"{info.thermodynamic_guarantees.split(';')[-1].strip()}")
            print(f"    checks: {checks}")
        except Exception as exc:  # noqa: BLE001
            checks["error"] = str(exc)[:200]
            print(f"--- {name} FAILED: {exc}")
        results[name] = checks

    def ok(c):
        return all(v is True or (isinstance(v, str) and "guard" in v)
                   for v in c.values())

    passed = all(ok(c) for c in results.values())
    print("\n" + ("RELEASE SMOKE TEST PASSED" if passed
                  else "RELEASE SMOKE TEST FAILED"))
    for name, c in results.items():
        print(f"  {name}: {'PASS' if ok(c) else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
