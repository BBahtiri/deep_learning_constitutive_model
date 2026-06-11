"""Stateful one-step API must reproduce the vectorized sequence forward pass,
support reset, repeated calls and variable dt."""

import numpy as np

from test_inference_api import tiny_run  # noqa: F401
from test_inference_roundtrip import CONDS, ramp

from pidl.inference import ConstitutiveSurrogate


def test_step_matches_rollout(tiny_run):  # noqa: F811
    run, kind = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    strain = np.stack([ramp(T=20), 0.6 * ramp(T=20)])
    dts = np.full(strain.shape, 0.1)
    ref = s.rollout(strain, 0.1, CONDS)["sigma"][..., 0]

    s.initialize(CONDS)
    seq = []
    for t in range(strain.shape[1]):
        out = s.step(strain[:, t], dts[:, t])
        seq.append(out["sigma"])
    got = np.stack(seq, axis=1)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=1e-3)


def test_reset_reproduces(tiny_run):  # noqa: F811
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    s.initialize(CONDS)
    a = [s.step(0.001 * t, 0.1)["sigma"] for t in range(5)]
    s.reset()
    b = [s.step(0.001 * t, 0.1)["sigma"] for t in range(5)]
    np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-7)


def test_variable_dt_and_stability(tiny_run):  # noqa: F811
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    s.initialize(CONDS)
    rng = np.random.default_rng(0)
    for t in range(50):
        out = s.step(0.0005 * t, float(rng.uniform(0.01, 2.0)))
        assert np.all(np.isfinite(out["sigma"]))
        assert np.all(np.abs(out["z"]) < 1e3), "latent state unstable"
