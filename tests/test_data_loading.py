"""Data pipeline: strain semantics, kinematics, dt handling, resampling,
filename metadata."""

import os

import numpy as np
import pytest

from pidl.data import (Experiment, build_dataset, detect_cycles,
                       kinematics_from_stretch, load_directory, parse_filename,
                       resample_uniform_time, stretch_from_strain)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def fake_exp(n=200, cycles=2):
    t = np.linspace(0, 100, n)
    e = 0.04 * np.abs(np.sin(cycles * np.pi * t / 100)) * (t / 100 + 0.5)
    s = 2000 * e - 8000 * e ** 2
    return Experiment(name="fake", vnp=0, w=0, theta=23, time=t, strain=e,
                      stress=s)


def test_strain_transformations():
    eps = np.array([0.0, 0.01, 0.05])
    np.testing.assert_allclose(stretch_from_strain(eps, "log"), np.exp(eps))
    np.testing.assert_allclose(stretch_from_strain(eps, "engineering"), 1 + eps)
    np.testing.assert_allclose(stretch_from_strain(eps, "stretch"), eps)
    with pytest.raises(ValueError):
        stretch_from_strain(eps, "bogus")


def test_C_from_lambda():
    lam = np.array([1.0, 1.02, 1.07])
    C = kinematics_from_stretch(lam, "C")
    np.testing.assert_allclose(C[..., 0], lam ** 2)


def test_invariants_iso():
    lam = np.array([1.0])
    inv = kinematics_from_stretch(lam, "invariants_iso")
    np.testing.assert_allclose(inv[0], [3.0, 3.0], atol=1e-12)  # reference
    lam2 = np.array([1.1])
    i1, i2 = kinematics_from_stretch(lam2, "invariants_iso")[0]
    assert i1 > 3 and i2 > 3


def test_filename_parsing():
    meta = parse_filename("epoxy_2_1_3.mat")
    assert meta == {"vnp": 5.0, "w": 0.0, "theta": 50.0}
    with pytest.raises(ValueError):
        parse_filename("epoxy_9_1_1.mat")
    with pytest.raises(ValueError):
        parse_filename("something_else.mat")


def test_dt_sequence_physical():
    ds = build_dataset([fake_exp()], seq_len=50, dt_mode="physical")
    dt_col = ds.feature_names.index("dt")
    dts = ds.x[0, :, dt_col]
    assert np.all(dts > 0)
    np.testing.assert_allclose(dts[1:], np.diff(ds.time[0]), atol=1e-12)
    # mean mode: constant
    ds2 = build_dataset([fake_exp()], seq_len=50, dt_mode="mean")
    assert np.allclose(ds2.x[0, :, dt_col], ds2.x[0, 0, dt_col])


def test_resample_preserves_endpoints_and_monotonic_time():
    exp = fake_exp(n=777)
    r = resample_uniform_time(exp, 100)
    assert r.time[0] == exp.time[0] and r.time[-1] == exp.time[-1]
    assert np.all(np.diff(r.time) > 0)
    np.testing.assert_allclose(r.strain[0], exp.strain[0], atol=1e-12)
    np.testing.assert_allclose(r.stress[-1], exp.stress[-1], atol=1e-9)


def test_cycle_detection_counts():
    exp = fake_exp(cycles=3)
    cyc = detect_cycles(exp.strain, exp.stress, exp.time)
    assert len(cyc) == 3


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "data_experiments_train")),
                    reason="experimental data not present")
def test_real_data_loads_and_validates():
    exps = load_directory(os.path.join(REPO, "data_experiments_train"))
    assert len(exps) == 12
    conds = {(e.vnp, e.w, e.theta) for e in exps}
    assert conds == {(v, w, t) for v in (0.0, 10.0) for w in (0.0, 1.0)
                     for t in (-20.0, 23.0, 60.0)}
    ds = build_dataset(exps, seq_len=200)
    assert ds.x.shape == (12, 200, 5)
    assert np.all(np.isfinite(ds.x)) and np.all(np.isfinite(ds.sigma))
