"""Chain-rule correctness of the energy-to-stress derivation.

The defining property (docs/paper_to_code_mapping.md item 3.1):
    S_phys = 2 d(psi_phys)/dC  at FIXED internal variables z,
with psi_phys = s_psi * psi_hat and C~ = (C - m_C)/s_C.
"""

import numpy as np
import pytest
import tensorflow as tf

from pidl.models import RepairedPIDL
from pidl.models.energy import PICNNEnergy

CONSTS = dict(m_C=1.04, s_C=0.06, m_dt=0.5, s_dt=0.2, s_sigma=70.0, dt_ref=0.8)


def make_inputs(B=3, T=12, seed=0):
    rng = np.random.default_rng(seed)
    lam = 1.0 + 0.05 * rng.random((B, T))
    lam[:, 0] = 1.0
    C = lam ** 2
    x = np.zeros((B, T, 5), dtype=np.float32)
    x[..., 0] = (C - CONSTS["m_C"]) / CONSTS["s_C"]
    x[..., 1] = rng.uniform(-0.5, 0.5, (B, T))
    x[..., 2] = rng.uniform(-1, 1, (B, 1))
    x[..., 3] = rng.choice([-1.0, 1.0], (B, 1))
    x[..., 4] = rng.uniform(-1, 1, (B, 1))
    return {"x": tf.constant(x), "lam": tf.constant(lam[..., None], tf.float32)}, C


class QuadraticEnergy(tf.keras.layers.Layer):
    """Analytic psi_raw = k * y^2 (independent of conditioning)."""

    def __init__(self, k=0.7):
        super().__init__()
        self.k = k

    def call(self, inputs):
        y, _ = inputs
        return self.k * tf.reduce_sum(y ** 2, axis=-1, keepdims=True)


def test_analytic_quadratic_energy_machine_precision():
    """With psi_raw = k C~^2 the stress must equal the hand-derived value."""
    model = RepairedPIDL(n_internal=4, **CONSTS, stress_measure="pk2")
    inputs, C = make_inputs()
    _ = model(inputs)                      # build
    k = 0.7
    model.energy = QuadraticEnergy(k)
    out = model(inputs)
    Ctil = (C - CONSTS["m_C"]) / CONSTS["s_C"]
    s_psi = 0.5 * CONSTS["s_sigma"] * CONSTS["s_C"]
    S_expected = 2.0 * (s_psi / CONSTS["s_C"]) * 2.0 * k * Ctil
    np.testing.assert_allclose(out["S"][..., 0], S_expected, rtol=1e-5)


def test_finite_difference_at_fixed_z():
    """Model stress == central finite difference of its own physical energy
    at fixed internal variables (partial, not total, derivative)."""
    tf.random.set_seed(1)
    model = RepairedPIDL(n_internal=4, **CONSTS, stress_measure="pk2")
    inputs, C = make_inputs()
    out = model(inputs)
    z = out["z"]
    env = inputs["x"][..., 2:5]
    cond = tf.concat([z, env], axis=-1)

    def psi_phys(Cphys):
        Ctil = (Cphys - model.m_C) / model.s_C
        y = tf.constant(Ctil[..., None], tf.float32)
        y_ref = tf.fill(tf.shape(y), model.Ctil_ref)
        p = model.energy([y, cond]) - model.energy([y_ref, cond])
        return model.s_psi * np.asarray(p)[..., 0]

    # h large enough to avoid float32 catastrophic cancellation; still small
    # against the C-range (s_C = 0.06). A wrong scale factor (s_C, s_psi, x2)
    # or z-contamination would be off by >= 6x, far outside the tolerance.
    h = 2e-3
    S_fd = 2.0 * (psi_phys(C + h) - psi_phys(C - h)) / (2 * h)
    np.testing.assert_allclose(np.asarray(out["S"])[..., 0], S_fd,
                               rtol=5e-2, atol=1e-4)


def test_zero_energy_zero_stress():
    """No affine offsets anywhere: zero energy => exactly zero stress."""
    model = RepairedPIDL(n_internal=4, **CONSTS)
    inputs, _ = make_inputs()
    _ = model(inputs)

    class ZeroEnergy(tf.keras.layers.Layer):
        def call(self, inp):
            y, _ = inp
            return tf.zeros_like(y[..., :1])

    model.energy = ZeroEnergy()
    out = model(inputs)
    assert float(tf.reduce_max(tf.abs(out["sigma"]))) == 0.0
    assert float(tf.reduce_max(tf.abs(out["D"]))) == 0.0


def test_measure_conversion_factors():
    """sigma_cauchy = lambda^2 S and P = lambda S on the same energy."""
    outs = {}
    for measure in ("pk2", "pk1", "cauchy"):
        tf.keras.utils.set_random_seed(7)
        model = RepairedPIDL(n_internal=3, **CONSTS, stress_measure=measure)
        inputs, _ = make_inputs(seed=3)
        outs[measure] = model(inputs)
    lam = np.asarray(make_inputs(seed=3)[0]["lam"])
    np.testing.assert_allclose(np.asarray(outs["pk1"]["sigma"]),
                               np.asarray(outs["pk2"]["sigma"]) * lam, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(outs["cauchy"]["sigma"]),
                               np.asarray(outs["pk2"]["sigma"]) * lam ** 2,
                               rtol=1e-5)


def test_invariant_mode_reference_consistency():
    """invariants_iso path: at C = I the energy input is exactly 0 and psi_hat = 0."""
    model = RepairedPIDL(n_internal=3, **CONSTS, energy_inputs="invariants_iso")
    inputs, C = make_inputs(seed=5)
    out = model(inputs)
    # first timestep has lam = 1 -> psi_hat must vanish there
    np.testing.assert_allclose(np.asarray(out["psi_hat"])[:, 0, 0], 0.0,
                               atol=1e-6)
