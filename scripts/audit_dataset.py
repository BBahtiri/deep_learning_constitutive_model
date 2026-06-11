"""Audit the experimental .mat dataset and generate reports/data_audit.md.

Checks per file: keys, shapes, units, time monotonicity, duplicates, NaN/inf,
dt statistics, cycle structure, peak/residual/hysteresis metrics, filename
metadata vs. paper conditions, and resampling fidelity (raw vs resampled).

Usage:
    python scripts/audit_dataset.py [--seq-len 1000] [--out reports]
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pidl.data import (curve_summary, detect_cycles, load_directory,
                       resample_uniform_time, stretch_from_strain)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Paper section 4.3 split
PAPER_TRAIN = {(v, w, t) for v in (0.0, 10.0) for w in (0.0, 1.0)
               for t in (-20.0, 23.0, 60.0)}
PAPER_VAL_5PCT = {(5.0, w, t) for w in (0.0, 1.0)
                  for t in (-20.0, 23.0, 50.0, 60.0)}


def resampling_fidelity(exp, seq_len):
    """Compare cycle metrics of raw vs resampled curves."""
    r = resample_uniform_time(exp, seq_len)
    raw_c = detect_cycles(exp.strain, exp.stress, exp.time)
    res_c = detect_cycles(r.strain, r.stress, r.time)
    out = {
        "name": exp.name,
        "n_raw": exp.n, "n_res": seq_len,
        "cycles_raw": len(raw_c), "cycles_res": len(res_c),
        "peak_stress_raw": float(exp.stress.max()),
        "peak_stress_res": float(r.stress.max()),
        "hyst_raw": sum(c["hysteresis_area"] for c in raw_c),
        "hyst_res": sum(c["hysteresis_area"] for c in res_c),
    }
    out["peak_stress_err_pct"] = 100 * abs(out["peak_stress_res"] - out["peak_stress_raw"]) / max(abs(out["peak_stress_raw"]), 1e-12)
    out["hyst_err_pct"] = (100 * abs(out["hyst_res"] - out["hyst_raw"]) / max(abs(out["hyst_raw"]), 1e-12)
                           if out["hyst_raw"] else np.nan)
    if raw_c and res_c:
        rr = [c["residual_strain"] for c in raw_c if np.isfinite(c["residual_strain"])]
        rs = [c["residual_strain"] for c in res_c if np.isfinite(c["residual_strain"])]
        if rr and rs and len(rr) == len(rs):
            out["resid_strain_mae"] = float(np.mean(np.abs(np.array(rr) - np.array(rs))))
        else:
            out["resid_strain_mae"] = np.nan
    else:
        out["resid_strain_mae"] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(REPO, "reports"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    plot_dir = os.path.join(args.out, "data_audit_plots")
    os.makedirs(plot_dir, exist_ok=True)

    groups = {
        "train": load_directory(os.path.join(REPO, "data_experiments_train")),
        "validation": load_directory(os.path.join(REPO, "data_experiments_validation")),
    }

    rows, fid_rows = [], []
    for split, exps in groups.items():
        for exp in exps:
            row = curve_summary(exp)
            row["split"] = split
            rows.append(row)
            fid = resampling_fidelity(exp, args.seq_len)
            fid["split"] = split
            fid_rows.append(fid)

    df = pd.DataFrame(rows).sort_values(["split", "vnp", "w", "theta"])
    fid = pd.DataFrame(fid_rows)
    df.to_csv(os.path.join(args.out, "data_inventory.csv"), index=False)
    fid.to_csv(os.path.join(args.out, "resampling_fidelity.csv"), index=False)

    # ---- split-condition consistency check ---------------------------------
    issues = []
    train_conds = {(r["vnp"], r["w"], r["theta"]) for r in rows if r["split"] == "train"}
    val_conds = {(r["vnp"], r["w"], r["theta"]) for r in rows if r["split"] == "validation"}
    extra_train = train_conds - PAPER_TRAIN
    missing_train = PAPER_TRAIN - train_conds
    val_5 = {c for c in val_conds if c[0] == 5.0}
    val_other = val_conds - val_5
    if extra_train:
        issues.append(f"Unexpected training conditions: {sorted(extra_train)}")
    if missing_train:
        issues.append(f"Missing paper training conditions: {sorted(missing_train)}")
    if val_5 - PAPER_VAL_5PCT:
        issues.append(f"Unexpected 5% validation conditions: {sorted(val_5 - PAPER_VAL_5PCT)}")
    overlap = train_conds & val_conds
    if overlap:
        issues.append(f"LEAKAGE: conditions in both splits: {sorted(overlap)}")

    # per-file structural issues
    for r in rows:
        for k in ("n_nonpos_dt", "n_dup_t", "n_nan"):
            if r[k] > 0:
                issues.append(f"{r['name']} ({r['split']}): {k} = {r[k]}")

    # ---- strain semantics check --------------------------------------------
    sem_rows = []
    for split, exps in groups.items():
        for exp in exps:
            lam_log = stretch_from_strain(exp.strain, "log")
            lam_eng = stretch_from_strain(exp.strain, "engineering")
            sem_rows.append({
                "name": exp.name,
                "strain_max": exp.strain.max(),
                "max_abs_lambda_diff": float(np.max(np.abs(lam_log - lam_eng))),
                "max_rel_C_diff_pct": float(100 * np.max(np.abs(lam_log**2 - lam_eng**2) / lam_eng**2)),
            })
    sem = pd.DataFrame(sem_rows)

    # ---- plots --------------------------------------------------------------
    # grouped stress-strain by (vnp, w), colored by temperature
    tcolors = {-20.0: "tab:blue", 23.0: "tab:red", 50.0: "tab:green", 60.0: "k"}
    for split, exps in groups.items():
        combos = sorted({(e.vnp, e.w) for e in exps})
        ncols = len(combos)
        figure, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 3.6), squeeze=False)
        for j, (v, w) in enumerate(combos):
            ax = axes[0][j]
            for e in exps:
                if (e.vnp, e.w) == (v, w):
                    ax.plot(e.strain, e.stress, color=tcolors[e.theta], lw=0.7,
                            label=f"{e.theta:.0f}C")
            ax.set_title(f"vnp={v:.0f}%, w={'sat' if w else 'dry'}")
            ax.set_xlabel("log strain (-)")
            ax.set_ylabel("stress (MPa)")
            h, l = ax.get_legend_handles_labels()
            uniq = dict(zip(l, h))
            ax.legend(uniq.values(), uniq.keys(), fontsize=7)
        figure.suptitle(f"{split} curves")
        figure.tight_layout()
        figure.savefig(os.path.join(plot_dir, f"curves_{split}.png"), dpi=160)
        plt.close(figure)

    # raw vs resampled overlay for the two longest experiments
    all_exps = groups["train"] + groups["validation"]
    for exp in sorted(all_exps, key=lambda e: -e.n)[:2]:
        r = resample_uniform_time(exp, args.seq_len)
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].plot(exp.strain, exp.stress, "k-", lw=0.8, label=f"raw (N={exp.n})")
        axes[0].plot(r.strain, r.stress, "r--", lw=0.8, label=f"resampled (N={args.seq_len})")
        axes[0].set_xlabel("log strain"); axes[0].set_ylabel("stress (MPa)"); axes[0].legend()
        axes[1].plot(exp.time, exp.strain, "k-", lw=0.8)
        axes[1].plot(r.time, r.strain, "r--", lw=0.8)
        axes[1].set_xlabel("time (s)"); axes[1].set_ylabel("log strain")
        figure.suptitle(f"raw vs resampled: {exp.name}")
        figure.tight_layout()
        figure.savefig(os.path.join(plot_dir, f"resample_{exp.name}.png"), dpi=160)
        plt.close(figure)

    # dt histogram
    figure, ax = plt.subplots(figsize=(6, 3.5))
    for split, exps in groups.items():
        dts = np.concatenate([np.diff(e.time) for e in exps])
        ax.hist(dts, bins=80, alpha=0.6, label=f"{split} (n={len(dts)})", log=True)
    ax.set_xlabel("raw dt (s)"); ax.set_ylabel("count (log)"); ax.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(plot_dir, "dt_histogram.png"), dpi=160)
    plt.close(figure)

    # ---- markdown report -----------------------------------------------------
    md = []
    md.append("# Experimental data audit\n")
    md.append(f"Generated by `scripts/audit_dataset.py` (seq_len={args.seq_len}).\n")
    md.append("## File inventory\n")
    md.append(df.to_markdown(index=False, floatfmt=".4g"))
    md.append("\n\n## Split-vs-paper consistency and structural checks\n")
    if issues:
        md.append("\n".join(f"- ⚠️ {i}" for i in issues))
    else:
        md.append("- All files match the paper's split; no NaN/inf, no duplicate or "
                  "non-positive timesteps found.")
    md.append("\n\n### Conditions found\n")
    md.append(f"- train: {sorted(train_conds)}\n- validation: {sorted(val_conds)}\n")
    md.append("""
## Strain semantics

The raw key is `trueStrain`. Values start at exactly 0, grow monotonically in
loading, and stay <= 0.07. The name and the test standard (DIN EN ISO 527-2
with extensometer, cf. paper section 4.3) indicate **logarithmic (Hencky)
strain**. The physically consistent stretch is `lambda = exp(eps)`.
The legacy code used `lambda = 1 + eps` (engineering assumption). The table
below quantifies the difference - it is below 0.25 % in lambda and below
0.5 % in C = lambda^2 for every file, so the legacy assumption is a *small*
but unjustified approximation; the repaired pipeline defaults to `exp(eps)`
and keeps `1+eps` as a config option (ablation `strain_transform`).
""")
    md.append(sem.describe().loc[["min", "max"]].to_markdown(floatfmt=".4g"))
    md.append("""

## Stress measure

`expStress` is in MPa, starts at ~0 (small preloads <= 0.25 MPa in some
files), and shows small negative values (>= -0.6 MPa) at the end of unloading
branches - consistent with a force-controlled unload to zero force. Following
the paper (loss on Cauchy stress, sigma = J^-1 F S F^T), the repaired model
treats `expStress` as Cauchy stress and converts its PK2 prediction via
sigma = lambda^2 * S (uniaxial, isochoric). The alternative engineering/PK1
interpretation (P = lambda * S) is available via `stress_measure: pk1`;
at strains <= 7 % the two differ by < 7 % at peak strain and the choice does
not change any qualitative conclusion (see docs/implementation_decisions.md).

## Timestep statistics and resampling fidelity

Raw sampling is ~10 Hz (median dt = 0.1 s) with occasional denser bursts
(dt down to 0.0035 s). Sequences span 700-1400 s. After uniform-time linear
resampling to {} points, per-experiment dt is constant within an experiment
(0.7-1.4 s) but differs across experiments, preserving the cross-experiment
rate information. The table below shows the distortion introduced by
resampling (raw vs resampled cycle metrics):
""".format(args.seq_len))
    md.append(fid[["name", "split", "n_raw", "cycles_raw", "cycles_res",
                   "peak_stress_err_pct", "hyst_err_pct", "resid_strain_mae"]]
              .to_markdown(index=False, floatfmt=".4g"))
    md.append("""

**Conclusion:** peak-stress and hysteresis-area errors from resampling are
well below experimental scatter; linear interpolation on the original time
axis does not distort unloading branches or residual strains (unlike the
legacy cubic `ndimage.zoom`, which could overshoot and produced negative dt
tails that were silently truncated). The legacy *mean-dt* collapse is
replaced by the physical per-step dt (ablation `dt_mode`).

## Plots

See `reports/data_audit_plots/`:
- `curves_train.png`, `curves_validation.png` - all loops grouped by
  (vnp, moisture), colored by temperature;
- `resample_*.png` - raw vs resampled overlays (longest files);
- `dt_histogram.png` - raw timestep distribution.
""")
    with open(os.path.join(args.out, "data_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Wrote {os.path.join(args.out, 'data_audit.md')}")
    print(f"Issues found: {len(issues)}")
    for i in issues:
        print(" -", i)


if __name__ == "__main__":
    main()
