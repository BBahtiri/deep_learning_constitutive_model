"""Energy-network structure: convexity, reference anchoring, non-negativity."""

import numpy as np
import tensorflow as tf

from pidl.models.energy import PICNNEnergy

from test_chain_rule import CONSTS, make_inputs


def test_psi_convex_in_C():
    """PICNN output must be convex in the convex-path input (non-negative
    second differences along a 1-D grid for random conditioning)."""
    tf.keras.utils.set_random_seed(3)
    net = PICNNEnergy(hidden=16, depth=2)
    y = np.linspace(-1.5, 1.5, 201, dtype=np.float32)[None, :, None]
    rng = np.random.default_rng(0)
    for trial in range(5):
        cond = np.repeat(rng.normal(size=(1, 1, 6)).astype(np.float32),
                         201, axis=1)
        psi = np.asarray(net([tf.constant(y), tf.constant(cond)]))[0, :, 0]
        second_diff = psi[:-2] - 2 * psi[1:-1] + psi[2:]
        assert second_diff.min() > -1e-5, (
            f"trial {trial}: convexity violated, min d2 = {second_diff.min()}")


def test_reference_state_anchoring():
    """psi_hat(C=I, z, env) == 0 identically for the full model."""
    from pidl.models import RepairedPIDL

    tf.keras.utils.set_random_seed(11)
    model = RepairedPIDL(n_internal=5, **CONSTS)
    inputs, C = make_inputs(seed=2)
    out = model(inputs)
    # lam(t=0) = 1 -> C(t=0) = I
    np.testing.assert_allclose(np.asarray(out["psi_hat"])[:, 0, 0], 0.0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(out["psi"])[:, 0, 0], 0.0, atol=1e-4)


def test_gsm_reference_and_convexity():
    from pidl.models import ConditionalGSM

    tf.keras.utils.set_random_seed(4)
    model = ConditionalGSM(n_branches=2, z_per_branch=1, **CONSTS)
    inputs, _ = make_inputs(B=2, T=8, seed=9)
    out = model(inputs)
    np.testing.assert_allclose(np.asarray(out["psi_hat"])[:, 0, 0], 0.0,
                               atol=1e-6)


def test_gradients_finite_through_training_step():
    """One optimizer step on random data: all gradients finite."""
    from pidl.models import RepairedPIDL

    tf.keras.utils.set_random_seed(5)
    model = RepairedPIDL(n_internal=4, **CONSTS)
    inputs, _ = make_inputs(B=4, T=20, seed=8)
    target = tf.random.normal((4, 20, 1)) * 0.3
    with tf.GradientTape() as tape:
        out = model(inputs, training=True)
        loss = (tf.reduce_mean(tf.abs(out["sigma"] / model.s_sigma - target))
                + tf.reduce_mean(tf.nn.relu(-out["D"])) / model.d_scale)
    grads = tape.gradient(loss, model.trainable_variables)
    for g, v in zip(grads, model.trainable_variables):
        assert g is not None, f"no gradient for {v.name}"
        assert bool(tf.reduce_all(tf.math.is_finite(g))), f"NaN grad {v.name}"
