"""Tests for the mae-optimization additions: exponential-integrator cell
(discretization stability), temperature representations, timestep weights,
learned initial state, latent regularization."""

import numpy as np
import tensorflow as tf

from test_chain_rule import CONSTS, make_inputs


def test_expint_cell_discretization_invariance():
    """Halving dt and doubling the number of steps must give (nearly) the
    same final state - the property LSTM/GRU lack."""
    from pidl.models.cells import ExpIntCell

    tf.keras.utils.set_random_seed(0)
    cell = ExpIntCell(units=6)
    x_feat = tf.random.normal((3, 4))

    def rollout(n_steps, dt):
        s = tf.zeros((3, 6))
        inp = tf.concat([x_feat, tf.fill((3, 1), dt)], axis=-1)
        for _ in range(n_steps):
            _, [s] = cell(inp, [s])
        return s

    s_coarse = rollout(10, 1.0)
    s_fine = rollout(40, 0.25)
    diff = float(tf.reduce_max(tf.abs(s_coarse - s_fine)))
    scale = float(tf.reduce_max(tf.abs(s_fine))) + 1e-9
    assert diff / scale < 0.08, f"not discretization-stable: rel diff {diff/scale}"


def test_expint_cell_bounded_update():
    """For ANY dt the update is a convex combination -> no state explosion."""
    from pidl.models.cells import ExpIntCell

    tf.keras.utils.set_random_seed(1)
    cell = ExpIntCell(units=4)
    s = tf.random.normal((2, 4)) * 5
    for dt in (1e-6, 1.0, 1e6):
        inp = tf.concat([tf.random.normal((2, 3)),
                         tf.fill((2, 1), float(dt))], axis=-1)
        out, [s2] = cell(inp, [s])
        assert bool(tf.reduce_all(tf.math.is_finite(s2)))
        # |s2| <= max(|s|, |g|) <= max(|s|, 1) elementwise up to combination
        assert float(tf.reduce_max(tf.abs(s2))) <= max(
            float(tf.reduce_max(tf.abs(s))), 1.0) + 1e-5


def test_expint_model_end_to_end():
    from pidl.models import RepairedPIDL

    tf.keras.utils.set_random_seed(2)
    model = RepairedPIDL(n_internal=3, rnn="expint", rnn_layers=2, **CONSTS)
    inputs, _ = make_inputs(B=2, T=12, seed=3)
    out = model(inputs)
    assert out["sigma"].shape == (2, 12, 1)
    assert bool(tf.reduce_all(tf.math.is_finite(out["sigma"])))
    with tf.GradientTape() as tape:
        o = model(inputs, training=True)
        loss = tf.reduce_mean(tf.abs(o["sigma"]))
    grads = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None for g in grads)


def test_inv_kelvin_temperature_consumed():
    from pidl.models import RepairedPIDL

    for rep in ("inv_kelvin", "both"):
        tf.keras.utils.set_random_seed(4)
        model = RepairedPIDL(n_internal=3, temp_rep=rep, **CONSTS)
        inputs, _ = make_inputs(B=2, T=8, seed=5)
        x = tf.Variable(inputs["x"])
        with tf.GradientTape() as tape:
            out = model({"x": x, "lam": inputs["lam"]})
            s = tf.reduce_sum(tf.abs(out["sigma"]))
        g = tape.gradient(s, x)
        assert float(tf.reduce_max(tf.abs(g[..., 4]))) > 1e-8


def test_timestep_weights():
    from pidl.training import timestep_weights

    lam = np.exp(np.concatenate([np.linspace(0, 0.05, 50),
                                 np.linspace(0.05, 0.01, 50)]))[None, :]
    w = timestep_weights(lam, unloading_weight=2.0, cycle_ramp=0.5)
    assert w.shape == (1, 100, 1)
    np.testing.assert_allclose(w.mean(), 1.0, atol=1e-6)
    # unloading half must be weighted higher on average
    assert w[0, 55:95, 0].mean() > w[0, 5:45, 0].mean()


def test_learned_z0_and_z_l2():
    from pidl.models import RepairedPIDL

    for rnn in ("lstm", "gru"):
        tf.keras.utils.set_random_seed(6)
        model = RepairedPIDL(n_internal=3, rnn=rnn, learned_z0=True,
                             z_l2=1e-3, **CONSTS)
        inputs, _ = make_inputs(B=2, T=8, seed=7)
        with tf.GradientTape() as tape:
            out = model(inputs, training=True)
            loss = tf.reduce_mean(tf.abs(out["sigma"])) + tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_variables)
        z0_vars = [v for v in model.trainable_variables if "z0_" in v.name]
        assert z0_vars, "learned z0 nets missing"
        named = dict(zip([v.name for v in model.trainable_variables], grads))
        for v in z0_vars:
            assert named[v.name] is not None, f"no grad for {v.name}"
        assert model.losses, "z_l2 activity loss missing"
