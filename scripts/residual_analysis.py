"""Targeted residual analysis of a trained run (default: B1 tuned baseline).

Produces reports/residual_error_analysis.md + plots: per-curve loops with
residuals, loading/unloading error split, cycle-wise errors, error
localization (initial slope / peak / unloading / residual region / late
cycles), per-condition MAE fractions, and latent/energy trajectories for the
difficult conditions.

Usage:
    python scripts/residual_analysis.py --run experiments/<B1 dir> [--out reports]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from pidl.data import build_dataset, detect_cycles, load_directory


def segment_masks(strain, stress, cycles):
    """Masks for: initial slope, peak regions, loading, unloading,
    residual (near-zero-stress) regions, final cycle."""
    n = len(strain)
    masks = {}
    d = np.gradient(strain)
    masks["loading"] = d > 0
    masks["unloading"] = d < 0
    masks["initial"] = np.arange(n) < max(3, int(0.02 * n))
    peak = np.zeros(n, bool)
    resid = np.zeros(n, bool)
    final = np.zeros(n, bool)
    for c in cycles:
        ip = c["i_peak"]
        w = max(2, int(0.01 * n))
        peak[max(0, ip - w):min(n, ip + w)] = True
    if cycles:
        final[cycles[-1]["i_start"]:] = True
    smax = np.abs(stress).max()
    resid[np.abs(stress) < 0.05 * smax] = True
    masks["peak_region"] = peak
    masks["residual_region"] = resid & masks["unloading"]
    masks["final_cycle"] = final
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default=os.path.join(REPO, "reports"))
    args = ap.parse_args()
    run = args.run
    if run is None:
        cands = sorted([d for d in os.listdir(os.path.join(REPO, "experiments"))
                        if "B1_tuned_s42" in d])
        run = os.path.join(REPO, "experiments", cands[-1])

    plot_dir = os.path.join(args.out, "residual_plots")
    os.makedirs(plot_dir, exist_ok=True)

    with open(os.path.join(run, "config_resolved.json")) as f:
        cfg = json.load(f)
    seq_len = cfg["data"]["seq_len"]
    out = np.load(os.path.join(run, "evaluation", "val_outputs.npz"))
    sig_p = out["sigma_pred"]
    z = out["z"]
    psi = out["psi"]
    D = out["D"]
    val = build_dataset(load_directory(os.path.join(REPO, "data_experiments_validation")),
                        seq_len=seq_len,
                        strain_transform=cfg["data"]["strain_transform"])

    rows, seg_rows = [], []
    for i, name in enumerate(val.names):
        strain = np.log(val.lam[i])
        y, p = val.sigma[i], sig_p[i]
        err = p - y
        cycles = detect_cycles(strain, y, val.time[i])
        m = segment_masks(strain, y, cycles)
        c = val.conditions[i]
        row = {"name": name, **c, "MAE": np.abs(err).mean()}
        for seg, mask in m.items():
            row[f"MAE_{seg}"] = float(np.abs(err[mask]).mean()) if mask.any() else np.nan
        rows.append(row)
        for k, cyc in enumerate(cycles):
            s = slice(cyc["i_start"], cyc["i_end"] + 1)
            seg_rows.append({"name": name, "cycle": k,
                             "MAE_cycle": float(np.abs(err[s]).mean()),
                             "peak_err": float(p[cyc["i_peak"]] - y[cyc["i_peak"]])})

        # ---- plot: loop + residuals + z + psi ----
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
        axes[0].plot(strain, y, "k-", lw=0.9, label="meas")
        axes[0].plot(strain, p, "r--", lw=0.9, label="pred")
        axes[0].set_title(f"{name} ({c['vnp']:.0f}%/{'sat' if c['w'] else 'dry'}/{c['theta']:.0f}C)")
        axes[0].set_xlabel("log strain"); axes[0].set_ylabel("MPa"); axes[0].legend(fontsize=7)
        axes[1].plot(err, lw=0.7)
        axes[1].fill_between(range(len(err)), 0, err, where=m["unloading"],
                             alpha=0.4, color="tab:orange", label="unloading")
        axes[1].axhline(0, color="k", lw=0.5)
        axes[1].set_title("residual (MPa)"); axes[1].legend(fontsize=7)
        axes[2].plot(z[i], lw=0.6)
        axes[2].set_title("internal variables z")
        axes[3].plot(psi[i, :, 0], lw=0.8, label="psi")
        ax2 = axes[3].twinx()
        ax2.plot(D[i, :, 0], lw=0.5, color="tab:red", label="D")
        axes[3].set_title("psi (MPa) / D (MPa/s, red)")
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"residual_{name}.png"), dpi=140)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df["MAE_fraction_pct"] = 100 * df.MAE / df.MAE.sum()
    cyc_df = pd.DataFrame(seg_rows)
    df.to_csv(os.path.join(args.out, "residual_segments.csv"), index=False)
    cyc_df.to_csv(os.path.join(args.out, "residual_cycles.csv"), index=False)

    # cycle-index trend (early vs late cycles)
    cyc_trend = cyc_df.groupby("cycle")["MAE_cycle"].mean()

    seg_cols = [c for c in df.columns if c.startswith("MAE_") and c != "MAE_fraction_pct"]
    seg_mean = df[seg_cols].mean().sort_values(ascending=False)

    md = ["# Residual error analysis - B1 tuned baseline\n",
          f"Run: `{os.path.relpath(run, REPO)}`. Plots: `reports/residual_plots/`.\n",
          "## Per-condition MAE and segment decomposition (MPa)\n",
          df.round(3).to_markdown(index=False),
          "\n## Mean MAE by segment type (across curves)\n",
          seg_mean.round(3).to_frame("MAE [MPa]").to_markdown(),
          "\n## Cycle-index trend (mean MAE per cycle index)\n",
          cyc_trend.round(3).to_frame("MAE [MPa]").to_markdown()]
    with open(os.path.join(args.out, "residual_error_analysis.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(md))
    print(df[["name", "theta", "w", "MAE", "MAE_loading", "MAE_unloading",
              "MAE_final_cycle", "MAE_fraction_pct"]].round(3).to_string())
    print("\nsegment means:\n", seg_mean.round(3).to_string())
    print("\ncycle trend:\n", cyc_trend.round(3).to_string())


if __name__ == "__main__":
    main()
