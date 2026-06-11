"""Both required release models: step + rollout inference, finite values,
step-vs-rollout agreement, reload identity, determinism, GSM rollout-only."""

import os

import numpy as np
import pytest

from pidl.inference import ConstitutiveSurrogate

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAS_ARTIFACTS = os.path.isdir(os.path.join(REPO, "artifacts", "release"))
pytestmark = pytest.mark.skipif(not HAS_ARTIFACTS,
                                reason="release artifacts not packaged")

CONDS = [{"vnp": 5.0, "w": 0.0, "theta": 23.0},
         {"vnp": 0.0, "w": 1.0, "theta": 60.0}]


def history(T=60, emax=0.02):
    up = np.linspace(0, emax, T // 2)
    return np.concatenate([up, up[::-1]])


@pytest.fixture(scope="module")
def loaded():
    return {n: ConstitutiveSurrogate.from_pretrained(model_name=n)
            for n in ("paper_faithful", "optimized_expint")}


@pytest.mark.parametrize("name", ["paper_faithful", "optimized_expint"])
def test_rollout_finite_and_deterministic(loaded, name):
    s = loaded[name]
    strain = np.stack([history(), 0.5 * history()])
    o1 = s.rollout(strain, 0.5, CONDS)
    o2 = s.rollout(strain, 0.5, CONDS)
    for k in ("sigma", "psi", "D", "z"):
        assert np.all(np.isfinite(o1[k])), f"{name}: non-finite {k}"
    np.testing.assert_array_equal(o1["sigma"], o2["sigma"])


@pytest.mark.parametrize("name", ["paper_faithful", "optimized_expint"])
def test_step_matches_rollout(loaded, name):
    s = loaded[name]
    strain = np.stack([history(T=30), 0.7 * history(T=30)])
    ref = s.rollout(strain, 0.5, CONDS)["sigma"][..., 0]
    s.initialize(CONDS)
    got = np.stack([s.step(strain[:, t], 0.5)["sigma"]
                    for t in range(30)], axis=1)
    np.testing.assert_allclose(got, ref, atol=5e-3, rtol=1e-3)
    s.reset()
    got2 = np.stack([s.step(strain[:, t], 0.5)["sigma"]
                     for t in range(30)], axis=1)
    np.testing.assert_allclose(got, got2, atol=1e-7)  # reset reproduces


@pytest.mark.parametrize("name", ["paper_faithful", "optimized_expint"])
def test_reload_identity(name):
    strain = history(T=25)[None, :]
    a = ConstitutiveSurrogate.from_pretrained(model_name=name).rollout(
        strain, 0.5, [CONDS[0]])["sigma"]
    b = ConstitutiveSurrogate.from_pretrained(model_name=name).rollout(
        strain, 0.5, [CONDS[0]])["sigma"]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_strict_gsm_rollout_only():
    s = ConstitutiveSurrogate.from_pretrained(model_name="strict_gsm")
    out = s.rollout(history(T=40)[None, :], 1.0, [CONDS[0]])
    assert np.all(np.isfinite(out["sigma"]))
    assert float(out["D"].min()) >= -1e-8  # D >= 0 by construction
    s.initialize([CONDS[0]])
    with pytest.raises(NotImplementedError, match="rollout"):
        s.step(0.001, 0.5)


def test_models_differ():
    """The two primary models are genuinely different networks."""
    strain = history(T=40)[None, :]
    a = ConstitutiveSurrogate.from_pretrained("paper_faithful").rollout(
        strain, 0.5, [CONDS[0]])["sigma"]
    b = ConstitutiveSurrogate.from_pretrained("optimized_expint").rollout(
        strain, 0.5, [CONDS[0]])["sigma"]
    assert not np.allclose(a, b)
