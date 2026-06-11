"""Evaluation: per-condition metrics, cycle metrics, thermodynamic
diagnostics, and publication-quality plots."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import detect_cycles


# --------------------------------------------------------------------------
# scalar metrics
# --------------------------------------------------------------------------

def basic_metrics(y, p):
    y = np.ravel(y)
    p = np.ravel(p)
    err = p - y
    rng = y.max() - y.min()
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "NRMSE": float(np.sqrt(np.mean(err ** 2)) / rng) if rng > 0 else np.nan,
        "relL2": float(np.linalg.norm(err) / max(np.linalg.norm(y), 1e-12)),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "maxAbsErr": float(np.max(np.abs(err))),
    }


def _slope(x, y):
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def cycle_metrics(strain, y, p, time):
    """Peak stress, residual strain, slopes, hysteresis per cycle, softening."""
    cyc_y = detect_cycles(strain, y, time)
    cyc_p = detect_cycles(strain, p, time)
    rows = []
    for cy in cyc_y:
        i0, ip, i1 = cy["i_start"], cy["i_peak"], cy["i_end"]
        seg = slice(i0, i1 + 1)
        unl = slice(ip, i1 + 1)
        # residual strain where |stress| minimal on unloading branch
        res_y = strain[unl][np.argmin(np.abs(y[unl]))] if ip < i1 else np.nan
        res_p = strain[unl][np.argmin(np.abs(p[unl]))] if ip < i1 else np.nan
        nload = max(3, (ip - i0) // 5)
        rows.append({
            "cycle": cy["cycle"],
            "peak_stress_meas": y[ip], "peak_stress_pred": p[ip],
            "peak_stress_err": float(p[ip] - y[ip]),
            "residual_strain_meas": float(res_y),
            "residual_strain_pred": float(res_p),
            "residual_strain_err": float(res_p - res_y),
            "load_slope_meas": _slope(strain[i0:i0 + nload], y[i0:i0 + nload]),
            "load_slope_pred": _slope(strain[i0:i0 + nload], p[i0:i0 + nload]),
            "unload_slope_meas": _slope(strain[ip:ip + nload], y[ip:ip + nload]),
            "unload_slope_pred": _slope(strain[ip:ip + nload], p[ip:ip + nload]),
            "hyst_meas": float(-np.trapz(y[seg], strain[seg])),
            "hyst_pred": float(-np.trapz(p[seg], strain[seg])),
        })
    df = pd.DataFrame(rows)
    out = {"n_cycles": len(rows)}
    if len(rows):
        out.update({
            "peak_stress_MAE": float(df.peak_stress_err.abs().mean()),
            "residual_strain_MAE": float(df.residual_strain_err.abs().mean()),
            "hyst_area_MAE": float((df.hyst_pred - df.hyst_meas).abs().mean()),
            "hyst_area_rel_err": float(
                ((df.hyst_pred - df.hyst_meas).abs().sum()
                 / max(df.hyst_meas.abs().sum(), 1e-12))),
            "unload_slope_rel_err": float(np.nanmean(
                np.abs(df.unload_slope_pred - df.unload_slope_meas)
                / np.maximum(np.abs(df.unload_slope_meas), 1e-9))),
        })
        if len(rows) >= 2:
            soft_m = df.peak_stress_meas.diff().iloc[1:]
            soft_p = df.peak_stress_pred.diff().iloc[1:]
            out["softening_MAE"] = float((soft_p - soft_m).abs().mean())
    return out, df


def thermo_diagnostics(out_np):
    """out_np: dict of numpy arrays from a model forward pass."""
    D = np.ravel(out_np["D"])
    psi = np.ravel(out_np["psi_hat"])
    diag = {
        "neg_D_fraction": float(np.mean(D < 0)),
        "min_D": float(D.min()),
        "neg_D_mean_violation": float(np.abs(D[D < 0]).mean()) if (D < 0).any() else 0.0,
        "neg_psi_fraction": float(np.mean(psi < -1e-9)),
        "min_psi_hat": float(psi.min()),
        "grad_finite": bool(np.all(np.isfinite(out_np["sigma"]))
                            and np.all(np.isfinite(D))),
    }
    # reference-state check: psi at the first timestep of each sequence
    diag["psi_ref_max_abs"] = float(np.max(np.abs(out_np["psi_hat"][:, 0])))
    return diag


def evaluate_split(ds, sigma_pred, out_np=None):
    """Per-curve and aggregate metrics for one split.

    ds: pidl.data.Dataset (physical units); sigma_pred [n,T] MPa.
    """
    rows, cycles_all = [], []
    n10 = max(2, int(0.02 * ds.sigma.shape[1]))
    for i, name in enumerate(ds.names):
        y, p = ds.sigma[i], sigma_pred[i]
        strain = np.log(ds.lam[i])
        m = basic_metrics(y, p)
        de = strain[n10] - strain[0]
        if de != 0:
            m["init_tangent_err_MPa"] = float(
                (p[n10] - p[0]) / de - (y[n10] - y[0]) / de)
        cm, cdf = cycle_metrics(strain, y, p, ds.time[i])
        cdf["name"] = name
        cycles_all.append(cdf)
        m.update(cm)
        m.update(name=name, **ds.conditions[i])
        rows.append(m)
    per_curve = pd.DataFrame(rows)
    agg = {
        "MAE": float(per_curve.MAE.mean()),
        "RMSE": float(np.sqrt((per_curve.RMSE ** 2).mean())),
        "R2_mean": float(per_curve.R2.mean()),
        "relL2_mean": float(per_curve.relL2.mean()),
        "NRMSE_mean": float(per_curve.NRMSE.mean()),
        "maxAbsErr": float(per_curve.maxAbsErr.max()),
        "peak_stress_MAE": float(per_curve.get(
            "peak_stress_MAE", pd.Series(np.nan)).mean()),
        "hyst_area_rel_err": float(per_curve.get(
            "hyst_area_rel_err", pd.Series(np.nan)).mean()),
        "residual_strain_MAE": float(per_curve.get(
            "residual_strain_MAE", pd.Series(np.nan)).mean()),
    }
    if out_np is not None:
        agg.update(thermo_diagnostics(out_np))
    cyc = pd.concat(cycles_all, ignore_index=True) if cycles_all else pd.DataFrame()
    return agg, per_curve, cyc


def grouped_errors(per_curve: pd.DataFrame) -> pd.DataFrame:
    gs = []
    for key in ("theta", "w", "vnp"):
        g = per_curve.groupby(key)["MAE"].agg(["mean", "max", "count"])
        g.index = [f"{key}={v}" for v in g.index]
        gs.append(g)
    return pd.concat(gs)


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------

def plot_curves(ds, sigma_pred, outdir, prefix="val", model_label="model"):
    os.makedirs(outdir, exist_ok=True)
    for i, name in enumerate(ds.names):
        strain = np.log(ds.lam[i])
        fig, ax = plt.subplots(figsize=(5.2, 4))
        ax.plot(strain, ds.sigma[i], "k-", lw=1.0, label="experiment")
        ax.plot(strain, sigma_pred[i], "r--", lw=1.0, label=model_label)
        c = ds.conditions[i]
        ax.set_title(f"{name}: vnp={c['vnp']:.0f}%, "
                     f"{'sat' if c['w'] else 'dry'}, {c['theta']:.0f}C")
        ax.set_xlabel("log strain (-)")
        ax.set_ylabel("Cauchy stress (MPa)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{prefix}_{name}.png"), dpi=150)
        plt.close(fig)


def plot_overview(ds, sigma_pred, outdir, prefix="val"):
    """All curves in one grid figure."""
    n = len(ds.names)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows),
                             squeeze=False)
    for i, name in enumerate(ds.names):
        ax = axes[i // ncols][i % ncols]
        strain = np.log(ds.lam[i])
        ax.plot(strain, ds.sigma[i], "k-", lw=0.8)
        ax.plot(strain, sigma_pred[i], "r--", lw=0.8)
        c = ds.conditions[i]
        ax.set_title(f"{c['vnp']:.0f}%/{'s' if c['w'] else 'd'}/{c['theta']:.0f}C",
                     fontsize=8)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"{prefix}: experiment (black) vs prediction (red)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}_overview.png"), dpi=150)
    plt.close(fig)


def plot_thermo(out_np, ds, outdir, prefix="val"):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for i in range(len(ds.names)):
        axes[0].plot(out_np["psi"][i, :, 0], lw=0.7)
        axes[1].plot(out_np["D"][i, :, 0], lw=0.7)
        axes[2].plot(out_np["z"][i, :, :], lw=0.5)
    axes[0].set_title("free energy psi (MPa = MJ/m^3)")
    axes[1].set_title("dissipation rate D (MPa/s)")
    axes[1].axhline(0, color="r", ls=":", lw=1)
    axes[2].set_title("internal variables z")
    for ax in axes:
        ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}_thermo.png"), dpi=150)
    plt.close(fig)


def plot_loss_history(history_csv, outdir):
    df = pd.read_csv(history_csv)
    cols = [c for c in df.columns if c.startswith(("loss_", "val_loss"))]
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in cols:
        vals = df[c].replace(0, np.nan) if "diss" in c else df[c]
        ax.semilogy(df.epoch, vals, lw=0.9, label=c)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "loss_curves.png"), dpi=150)
    plt.close(fig)


def plot_condition_heatmap(per_curve: pd.DataFrame, outdir, prefix="val",
                           metric="MAE"):
    pc = per_curve.copy()
    pc["cond"] = pc.apply(
        lambda r: f"{r['vnp']:.0f}%/{'sat' if r['w'] else 'dry'}", axis=1)
    pivot = pc.pivot_table(index="cond", columns="theta", values=metric)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)),
                  [f"{t:.0f}C" for t in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="w", fontsize=8)
    fig.colorbar(im, ax=ax, label=f"{metric} (MPa)")
    ax.set_title(f"{prefix}: {metric} by condition")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}_heatmap_{metric}.png"), dpi=150)
    plt.close(fig)
