"""Command-line stress prediction with explicit model selection.

Usage:
    python scripts/predict.py --list-models

    python scripts/predict.py --model optimized_expint \
        --input examples/example_history.csv --output predictions.csv

    python scripts/predict.py --model paper_faithful \
        --input examples/example_history.csv \
        --output predictions_paper_faithful.csv

Input CSV columns:
    time [s], strain [log strain]            (required)
    vnp [%], w [0|1], theta [degC]           (optional; otherwise pass
                                              --vnp --moisture --theta)
Output CSV columns:
    time, strain, stress [MPa], free_energy [MPa]
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def list_models():
    from pidl.model_registry import DEFAULT_MODEL, get_model_info, list_models

    rows = []
    for name in list_models():
        i = get_model_info(name)
        mae = i.reference_metrics["val_MAE_MPa"]
        rows.append((name, i.architecture_family, i.intended_use.split(";")[0],
                     f"{mae:.2f} MPa",
                     "D>=0 by construction" if "BY CONSTRUCTION"
                     in i.thermodynamic_guarantees else
                     "soft dissipation penalty",
                     "default" if i.is_default else
                     ("optional" if i.is_optional else "")))
    headers = ["Model", "Architecture", "Intended use", "Reference MAE",
               "Thermodynamic guarantee", ""]
    widths = [max(len(str(r[k])) for r in rows + [tuple(headers)])
              for k in range(6)]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    print(f"\nDefault recommendation: {DEFAULT_MODEL}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None,
                    help="paper_faithful | optimized_expint | strict_gsm "
                         "(default: optimized_expint)")
    ap.add_argument("--input", help="CSV with time,strain[,vnp,w,theta]")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--vnp", type=float, default=None,
                    help="nanoparticle volume fraction in %% (if not in CSV)")
    ap.add_argument("--moisture", type=float, default=None,
                    help="0 = dry, 1 = saturated (if not in CSV)")
    ap.add_argument("--theta", type=float, default=None,
                    help="temperature in degC (if not in CSV)")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        list_models()
        return

    if not args.input:
        ap.error("--input is required (or use --list-models)")

    import numpy as np
    import pandas as pd

    from pidl.inference import ConstitutiveSurrogate

    surrogate = ConstitutiveSurrogate.from_pretrained(model_name=args.model)
    print(f"loaded model: {surrogate.model_name} "
          f"({surrogate.architecture_family})")

    df = pd.read_csv(args.input)
    for col in ("time", "strain"):
        if col not in df.columns:
            raise SystemExit(f"input CSV must contain a '{col}' column")
    cond = {}
    for key, flag in (("vnp", args.vnp), ("w", args.moisture),
                      ("theta", args.theta)):
        if key in df.columns:
            cond[key] = float(df[key].iloc[0])
        elif flag is not None:
            cond[key] = float(flag)
        else:
            raise SystemExit(
                f"condition '{key}' missing: add a CSV column or pass "
                f"--{'moisture' if key == 'w' else key}")

    t = df["time"].to_numpy(dtype=float)
    strain = df["strain"].to_numpy(dtype=float)
    dt = np.diff(t, prepend=t[0] - (t[1] - t[0]) if len(t) > 1 else 1.0)
    out = surrogate.rollout(strain[None, :], dt[None, :], [cond])
    res = pd.DataFrame({
        "time": t, "strain": strain,
        "stress": out["sigma"][0, :, 0],
        "free_energy": out["psi"][0, :, 0],
    })
    res.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(res)} steps; "
          f"stress range [{res.stress.min():.2f}, {res.stress.max():.2f}] MPa; "
          f"conditions {cond})")


if __name__ == "__main__":
    main()
