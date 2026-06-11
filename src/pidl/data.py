"""Data loading, strain semantics, resampling and dataset assembly.

Raw .mat files contain (verified in reports/data_audit.md):
    expStress  [N,1]  axial stress in MPa (starts ~0, small negative tails on unload)
    trueStrain [N,1]  axial logarithmic (Hencky) strain, eps = ln(L/L0), <= 0.07
    timeVec    [N,1]  monotonically increasing time in seconds, dt ~ 0.01..0.11 s

Filename convention ``epoxy_A_B_C.mat``:
    A: 1 -> v_np = 0 %, 2 -> 5 %, 3 -> 10 %
    B: 1 -> dry (w=0), 2 -> saturated (w=1)
    C: 1 -> -20 C, 2 -> 23 C, 3 -> 50 C, 4 -> 60 C
This map is validated against the paper's split in scripts/audit_dataset.py.

Strain transforms (cf. docs/paper_to_code_mapping.md item 1.1):
    log         lambda = exp(eps)        (physically correct for 'trueStrain')
    engineering lambda = 1 + eps         (legacy assumption)
    stretch     lambda = eps             (if the file already stored lambda)

Kinematics: scalar right Cauchy-Green C = lambda**2; optional isotropic
invariants under the isochoric assumption (J=1, lambda_t = lambda**-0.5):
    I1 = lambda**2 + 2/lambda, I2 = 2*lambda + lambda**-2, I3 = 1.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import scipy.io

VNP_MAP = {"1": 0.0, "2": 5.0, "3": 10.0}
MOISTURE_MAP = {"1": 0.0, "2": 1.0}
TEMP_MAP = {"1": -20.0, "2": 23.0, "3": 50.0, "4": 60.0}

FILENAME_RE = re.compile(r"epoxy_(\d)_(\d)_(\d)\.mat$")

FEATURE_NAMES = ["C", "dt", "vnp", "w", "theta"]


@dataclass
class Experiment:
    """One loading-unloading experiment in physical units."""

    name: str
    vnp: float          # nanoparticle volume fraction in %
    w: float            # moisture state 0 (dry) / 1 (saturated)
    theta: float        # temperature in degC
    time: np.ndarray    # [N] s
    strain: np.ndarray  # [N] raw stored strain (log strain)
    stress: np.ndarray  # [N] MPa
    source_path: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.time)


def parse_filename(filename: str) -> dict:
    m = FILENAME_RE.search(os.path.basename(filename))
    if not m:
        raise ValueError(f"Filename does not match epoxy_A_B_C.mat: {filename}")
    a, b, c = m.groups()
    if a not in VNP_MAP or b not in MOISTURE_MAP or c not in TEMP_MAP:
        raise ValueError(f"Unknown condition code in {filename}")
    return {"vnp": VNP_MAP[a], "w": MOISTURE_MAP[b], "theta": TEMP_MAP[c]}


def load_experiment(path: str, validate: bool = True) -> Experiment:
    mat = scipy.io.loadmat(path)
    for key in ("expStress", "trueStrain", "timeVec"):
        if key not in mat:
            raise KeyError(f"{path}: missing key {key}")
    stress = np.asarray(mat["expStress"], dtype=np.float64).ravel()
    strain = np.asarray(mat["trueStrain"], dtype=np.float64).ravel()
    time = np.asarray(mat["timeVec"], dtype=np.float64).ravel()
    if validate:
        n = len(time)
        if not (len(stress) == len(strain) == n):
            raise ValueError(f"{path}: length mismatch "
                             f"({len(stress)}, {len(strain)}, {n})")
        if n < 10:
            raise ValueError(f"{path}: sequence too short ({n})")
        for nm, arr in (("stress", stress), ("strain", strain), ("time", time)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{path}: non-finite values in {nm}")
        dt = np.diff(time)
        if np.any(dt <= 0):
            raise ValueError(f"{path}: non-monotonic time ({np.sum(dt <= 0)} steps)")
    cond = parse_filename(path)
    return Experiment(
        name=os.path.splitext(os.path.basename(path))[0],
        vnp=cond["vnp"], w=cond["w"], theta=cond["theta"],
        time=time, strain=strain, stress=stress, source_path=path,
    )


def load_directory(root: str, validate: bool = True) -> list[Experiment]:
    exps = []
    for fn in sorted(os.listdir(root)):
        if fn.endswith(".mat"):
            exps.append(load_experiment(os.path.join(root, fn), validate=validate))
    if not exps:
        raise FileNotFoundError(f"No .mat files in {root}")
    return exps


# --------------------------------------------------------------------------
# strain semantics
# --------------------------------------------------------------------------

def stretch_from_strain(strain: np.ndarray, transform: str = "log") -> np.ndarray:
    if transform == "log":
        return np.exp(strain)
    if transform == "engineering":
        return 1.0 + strain
    if transform == "stretch":
        return np.asarray(strain, dtype=np.float64)
    raise ValueError(f"Unknown strain transform: {transform}")


def kinematics_from_stretch(lam: np.ndarray, mode: str = "C") -> np.ndarray:
    """Return kinematic input columns. mode 'C' -> [C]; 'invariants_iso' -> [I1, I2]."""
    if mode == "C":
        return (lam ** 2)[..., None]
    if mode == "invariants_iso":
        i1 = lam ** 2 + 2.0 / lam
        i2 = 2.0 * lam + lam ** -2
        # I3 = 1 identically (isochoric) -> constant feature, omitted on purpose
        return np.stack([i1, i2], axis=-1)
    raise ValueError(f"Unknown kinematics mode: {mode}")


def convert_model_stress(S, lam, measure: str = "cauchy"):
    """Convert 2nd Piola-Kirchhoff S (model output, work-conjugate to C/2)
    to the experimental stress measure. Uniaxial, isochoric (J=1):
        cauchy: sigma = lambda^2 * S      pk1: P = lambda * S      pk2: S
    Works for both numpy arrays and tf tensors."""
    if measure == "cauchy":
        return S * lam ** 2
    if measure == "pk1":
        return S * lam
    if measure == "pk2":
        return S
    raise ValueError(f"Unknown stress measure: {measure}")


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------

def resample_uniform_time(exp: Experiment, n_points: int) -> Experiment:
    """Linear interpolation onto a uniform time grid spanning the experiment.

    Linear (not cubic-zoom) interpolation cannot overshoot at load reversals
    and keeps the physical time axis; the per-step dt after resampling equals
    (t_end - t_0) / (n_points - 1), which differs across experiments and
    therefore carries the experiment's true rate information.
    """
    t_new = np.linspace(exp.time[0], exp.time[-1], n_points)
    return Experiment(
        name=exp.name, vnp=exp.vnp, w=exp.w, theta=exp.theta,
        time=t_new,
        strain=np.interp(t_new, exp.time, exp.strain),
        stress=np.interp(t_new, exp.time, exp.stress),
        source_path=exp.source_path,
        meta={**exp.meta, "resampled_from": exp.n},
    )


# --------------------------------------------------------------------------
# cycle detection / curve metrics (used by audit + evaluation)
# --------------------------------------------------------------------------

def detect_cycles(strain: np.ndarray, stress: np.ndarray, time: np.ndarray,
                  prominence_frac: float = 0.02):
    """Split a cyclic loading-unloading test at strain maxima (load reversals).

    Returns a list of dicts, one per completed cycle (peak -> next valley),
    with peak stress/strain, residual strain at minimal stress during the
    unloading branch, and hysteresis area of the closed loading-unloading loop.
    """
    from scipy.signal import find_peaks

    rng = float(np.max(strain) - np.min(strain))
    if rng <= 0:
        return []
    peaks, _ = find_peaks(strain, prominence=prominence_frac * rng)
    valleys, _ = find_peaks(-strain, prominence=prominence_frac * rng)
    cycles = []
    starts = np.concatenate([[0], valleys])
    for k, p in enumerate(peaks):
        prev = starts[starts < p]
        nxt = valleys[valleys > p]
        i0 = int(prev[-1]) if len(prev) else 0
        i1 = int(nxt[0]) if len(nxt) else len(strain) - 1
        seg_e = strain[i0:i1 + 1]
        seg_s = stress[i0:i1 + 1]
        unload = slice(p - i0, len(seg_e))
        # residual strain: strain at minimum |stress| on the unloading branch
        ur = seg_s[unload]
        residual = float(seg_e[unload][np.argmin(np.abs(ur))]) if unload.start < len(seg_e) else np.nan
        area = float(-np.trapz(seg_s, seg_e))  # negative of signed area = dissipated energy
        cycles.append({
            "cycle": k,
            "i_start": i0, "i_peak": int(p), "i_end": i1,
            "peak_strain": float(strain[p]), "peak_stress": float(stress[p]),
            "residual_strain": residual,
            "hysteresis_area": area,
            "t_start": float(time[i0]), "t_end": float(time[i1]),
        })
    return cycles


def curve_summary(exp: Experiment) -> dict:
    dt = np.diff(exp.time)
    n10 = max(2, int(0.02 * exp.n))
    de = exp.strain[n10] - exp.strain[0]
    e_mod = (exp.stress[n10] - exp.stress[0]) / de if de != 0 else np.nan
    cycles = detect_cycles(exp.strain, exp.stress, exp.time)
    return {
        "name": exp.name, "vnp": exp.vnp, "w": exp.w, "theta": exp.theta,
        "n_raw": exp.n,
        "duration_s": float(exp.time[-1] - exp.time[0]),
        "dt_min": float(dt.min()), "dt_max": float(dt.max()),
        "dt_mean": float(dt.mean()), "dt_std": float(dt.std()),
        "n_nonpos_dt": int(np.sum(dt <= 0)),
        "n_dup_t": int(np.sum(dt == 0)),
        "n_nan": int(np.sum(~np.isfinite(exp.stress)) + np.sum(~np.isfinite(exp.strain))),
        "strain_max": float(exp.strain.max()), "strain_end": float(exp.strain[-1]),
        "stress_max": float(exp.stress.max()), "stress_min": float(exp.stress.min()),
        "stress_end": float(exp.stress[-1]),
        "init_tangent_MPa": float(e_mod),
        "n_cycles": len(cycles),
        "total_hysteresis": float(sum(c["hysteresis_area"] for c in cycles)),
        "mean_strain_rate": float(np.abs(np.diff(exp.strain)).sum()
                                  / (exp.time[-1] - exp.time[0])),
    }


# --------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------

@dataclass
class Dataset:
    """Stacked, resampled experiments in physical units.

    x: [n_exp, T, n_features] with FEATURE_NAMES order [C, dt, vnp, w, theta]
       (kinematics may occupy >1 column in invariant mode; names adjusted)
    sigma: [n_exp, T] measured stress (MPa)
    lam: [n_exp, T] stretch
    names/conditions for bookkeeping.
    """

    x: np.ndarray
    sigma: np.ndarray
    lam: np.ndarray
    names: list
    conditions: list
    feature_names: list
    time: np.ndarray


def build_dataset(exps: list[Experiment], seq_len: int = 1000,
                  strain_transform: str = "log", kinematics: str = "C",
                  dt_mode: str = "physical") -> Dataset:
    """Assemble a fixed-length dataset.

    dt_mode: 'physical'  per-step dt from the (resampled) time vector
             'mean'      legacy behaviour - one scalar mean dt per experiment
    """
    xs, sigmas, lams, names, conds, times = [], [], [], [], [], []
    for exp in exps:
        r = resample_uniform_time(exp, seq_len)
        lam = stretch_from_strain(r.strain, strain_transform)
        kin = kinematics_from_stretch(lam, kinematics)
        dt = np.empty(seq_len)
        dt[1:] = np.diff(r.time)
        dt[0] = dt[1]
        if dt_mode == "mean":
            dt[:] = dt.mean()
        cols = [kin] + [c[..., None] for c in (
            dt,
            np.full(seq_len, exp.vnp),
            np.full(seq_len, exp.w),
            np.full(seq_len, exp.theta),
        )]
        xs.append(np.concatenate(cols, axis=-1))
        sigmas.append(r.stress)
        lams.append(lam)
        names.append(exp.name)
        conds.append({"vnp": exp.vnp, "w": exp.w, "theta": exp.theta})
        times.append(r.time)
    kin_names = ["C"] if kinematics == "C" else ["I1", "I2"]
    return Dataset(
        x=np.stack(xs), sigma=np.stack(sigmas), lam=np.stack(lams),
        names=names, conditions=conds,
        feature_names=kin_names + ["dt", "vnp", "w", "theta"],
        time=np.stack(times),
    )
