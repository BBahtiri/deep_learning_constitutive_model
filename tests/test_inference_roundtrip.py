"""Inference API: load-from-run, units, determinism, NaN-freeness."""

import numpy as np

from test_inference_api import tiny_run  # noqa: F401  (fixture)

from pidl.inference import ConstitutiveSurrogate

CONDS = [{"vnp": 5.0, "w": 0.0, "theta": 23.0},
         {"vnp": 0.0, "w": 1.0, "theta": 60.0}]


def ramp(T=40, emax=0.03):
    half = T // 2
    up = np.linspace(0, emax, half)
    return np.concatenate([up, up[::-1]])


def test_rollout_finite_and_deterministic(tiny_run):  # noqa: F811
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    strain = np.stack([ramp(), 0.5 * ramp()])
    out1 = s.rollout(strain, 0.1, CONDS)
    out2 = s.rollout(strain, 0.1, CONDS)
    assert out1["sigma"].shape == (2, 40, 1)
    for k in ("sigma", "psi", "D", "z"):
        assert np.all(np.isfinite(out1[k])), f"non-finite {k}"
    np.testing.assert_array_equal(out1["sigma"], out2["sigma"])  # deterministic
    # output units: stress magnitudes must be in a plausible MPa range
    assert np.abs(out1["sigma"]).max() < 1e4


def test_reload_identical_predictions(tiny_run, tmp_path):  # noqa: F811
    run, _ = tiny_run
    s1 = ConstitutiveSurrogate.from_run(run)
    s2 = ConstitutiveSurrogate.from_run(run)   # fresh model + reload
    strain = np.stack([ramp(), 0.7 * ramp()])
    o1 = s1.rollout(strain, 0.1, CONDS)
    o2 = s2.rollout(strain, 0.1, CONDS)
    np.testing.assert_allclose(o1["sigma"], o2["sigma"], atol=1e-6)


def test_no_label_access(tiny_run):  # noqa: F811
    """The API signature physically cannot receive stress labels."""
    import inspect

    from pidl.inference import ConstitutiveSurrogate as CS

    for meth in (CS.step, CS.rollout):
        params = inspect.signature(meth).parameters
        assert "sigma" not in params and "stress" not in params
