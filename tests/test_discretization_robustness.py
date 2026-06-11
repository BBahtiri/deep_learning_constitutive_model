"""Discretization robustness: the expint architecture must give (nearly)
identical stress for the same physical path sampled at different rates;
checkpoint reload, reference state, finite gradients, condition batching."""

import numpy as np
import tensorflow as tf

from test_inference_api import make_tiny_run, tiny_run  # noqa: F401
from test_inference_roundtrip import CONDS, ramp

from pidl.inference import ConstitutiveSurrogate


def _refine(path, k):
    """Linear refinement of a path by factor k (same physical trajectory)."""
    T = len(path)
    t_old = np.linspace(0, 1, T)
    t_new = np.linspace(0, 1, k * (T - 1) + 1)
    return np.interp(t_new, t_old, path)


def test_expint_discretization_transfer(tmp_path):
    run = make_tiny_run(tmp_path, rnn="expint")
    s = ConstitutiveSurrogate.from_run(run)
    coarse = ramp(T=40)
    fine = _refine(coarse, 4)
    o_c = s.rollout(coarse[None, :], 0.4, [CONDS[0]])["sigma"][0, :, 0]
    o_f = s.rollout(fine[None, :], 0.1, [CONDS[0]])["sigma"][0, ::4, 0]
    scale = np.abs(o_f).max() + 1e-9
    rel = np.max(np.abs(o_c - o_f)) / scale
    assert rel < 0.08, f"expint not discretization-stable: rel diff {rel:.3f}"


def test_reference_state_zero_energy(tiny_run):  # noqa: F811
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    out = s.rollout(np.zeros((1, 10)), 0.1, [CONDS[0]])
    np.testing.assert_allclose(out["psi"][0, :, 0], 0.0, atol=1e-5)


def test_finite_gradients_through_loaded_model(tiny_run):  # noqa: F811
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    x = tf.Variable(tf.random.normal((2, 10, 5)) * 0.3)
    lam = tf.ones((2, 10, 1))
    with tf.GradientTape() as tape:
        out = s.model({"x": x, "lam": lam}, training=False)
        loss = tf.reduce_mean(tf.abs(out["sigma"]))
    g = tape.gradient(loss, x)
    assert g is not None and bool(tf.reduce_all(tf.math.is_finite(g)))


def test_condition_batching_consistency(tiny_run):  # noqa: F811
    """A batch of different conditions == each condition run separately."""
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    strain = np.stack([ramp(T=15), 0.5 * ramp(T=15)])
    batch = s.rollout(strain, 0.1, CONDS)["sigma"]
    for i, c in enumerate(CONDS):
        single = s.rollout(strain[i:i + 1], 0.1, [c])["sigma"]
        np.testing.assert_allclose(batch[i], single[0], atol=1e-5)


def test_checkpoint_reload_after_weight_change(tiny_run, tmp_path):  # noqa: F811
    """Saving, perturbing, reloading must restore identical predictions."""
    run, _ = tiny_run
    s = ConstitutiveSurrogate.from_run(run)
    strain = ramp(T=12)[None, :]
    before = s.rollout(strain, 0.1, [CONDS[0]])["sigma"]
    for v in s.model.trainable_variables:
        v.assign_add(tf.random.normal(v.shape) * 0.05)
    perturbed = s.rollout(strain, 0.1, [CONDS[0]])["sigma"]
    assert not np.allclose(before, perturbed)
    import os
    s.model.load_weights(os.path.join(run, "weights_best.h5"))
    after = s.rollout(strain, 0.1, [CONDS[0]])["sigma"]
    np.testing.assert_allclose(before, after, atol=1e-7)
