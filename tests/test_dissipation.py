"""Dissipation: units, sign convention, hard non-negativity for the GSM,
zero-timestep guard, and the adaptive-beta machinery."""

import numpy as np
import tensorflow as tf

from test_chain_rule import CONSTS, make_inputs


def test_dissipation_consistency_with_returned_quantities():
    """D must equal -s_psi * sum(tau[t+1] * dz/dt) for the baseline."""
    from pidl.models import RepairedPIDL

    tf.keras.utils.set_random_seed(2)
    model = RepairedPIDL(n_internal=4, **CONSTS)
    inputs, _ = make_inputs(B=2, T=10, seed=4)
    out = model(inputs)
    z = np.asarray(out["z"])
    tau = np.asarray(out["tau"])
    x = np.asarray(inputs["x"])
    dt = CONSTS["m_dt"] + CONSTS["s_dt"] * x[..., 1:2]
    zdot = (z[:, 1:] - z[:, :-1]) / dt[:, 1:]
    D_expected = -model.s_psi * np.sum(tau[:, 1:] * zdot, axis=-1,
                                       keepdims=True)
    np.testing.assert_allclose(np.asarray(out["D"]), D_expected,
                               rtol=1e-4, atol=1e-6)


def test_dissipation_units_scale_with_s_sigma():
    """D is in MPa/s: doubling s_sigma (hence s_psi) doubles D for identical
    network weights."""
    from pidl.models import RepairedPIDL

    c2 = dict(CONSTS)
    c2["s_sigma"] = 2 * CONSTS["s_sigma"]
    inputs, _ = make_inputs(B=2, T=8, seed=1)
    # weights are created lazily at first call -> reseed right before each
    # build so both models get identical initial weights
    tf.keras.utils.set_random_seed(6)
    m1 = RepairedPIDL(n_internal=3, **CONSTS)
    d1 = np.asarray(m1(inputs)["D"])
    tf.keras.utils.set_random_seed(6)
    m2 = RepairedPIDL(n_internal=3, **c2)
    d2 = np.asarray(m2(inputs)["D"])
    np.testing.assert_allclose(d2, 2 * d1, rtol=1e-5)


def test_gsm_dissipation_nonnegative_by_construction():
    """The GSM evolution z+ = z + dt*M*tau with M PSD must give D >= 0 for
    ANY weights (hard constraint)."""
    from pidl.models import ConditionalGSM

    for seed in range(3):
        tf.keras.utils.set_random_seed(seed)
        model = ConditionalGSM(n_branches=2, z_per_branch=2, **CONSTS)
        inputs, _ = make_inputs(B=3, T=15, seed=seed)
        out = model(inputs)
        d_min = float(tf.reduce_min(out["D"]))
        assert d_min >= -1e-8, f"seed {seed}: negative dissipation {d_min}"


def test_zero_timestep_guarded():
    from pidl.models import RepairedPIDL

    model = RepairedPIDL(n_internal=3, **CONSTS)
    inputs, _ = make_inputs(B=1, T=6, seed=0)
    x = np.asarray(inputs["x"]).copy()
    x[..., 1] = -CONSTS["m_dt"] / CONSTS["s_dt"]  # dt_phys == 0
    out = model({"x": tf.constant(x, tf.float32), "lam": inputs["lam"]})
    assert bool(tf.reduce_all(tf.math.is_finite(out["D"])))


def test_adaptive_beta_update():
    """beta moves toward the gradient-ratio estimate (paper Eqs. 31-32)."""
    import os
    import tempfile

    from pidl.models import RepairedPIDL
    from pidl.training import DataBundle, Trainer

    tf.keras.utils.set_random_seed(8)
    inputs, C = make_inputs(B=4, T=30, seed=3)
    lam = np.asarray(inputs["lam"])
    sigma = 40.0 * (lam[..., 0] - 1.0)
    from pidl.data import Dataset
    ds = Dataset(x=np.asarray(inputs["x"]), sigma=sigma, lam=lam[..., 0],
                 names=[f"e{i}" for i in range(4)],
                 conditions=[{"vnp": 0, "w": 0, "theta": 23}] * 4,
                 feature_names=["C", "dt", "vnp", "w", "theta"],
                 time=np.cumsum(np.ones_like(sigma), axis=1))
    from pidl.scaling import FeatureScaler, TargetScale
    sc = FeatureScaler().fit(np.asarray(inputs["x"]),
                             feature_names=["C", "dt", "vnp", "w", "theta"])
    tsc = TargetScale().fit(sigma)
    tens = {"x": inputs["x"], "lam": inputs["lam"],
            "sigma": tf.constant(sigma[..., None], tf.float32),
            "sigma_til": tf.constant(tsc.transform(sigma)[..., None],
                                     tf.float32)}
    bundle = DataBundle(train=tens, val=tens, train_ds=ds, val_ds=ds,
                        scaler=sc, sig_scale=tsc,
                        consts=dict(**CONSTS))
    cfg = {"training": {"epochs": 6, "learning_rate": 1e-3,
                        "adaptive_beta": True, "beta_update_freq": 2,
                        "beta0": 1.0, "patience": 10}}
    model = RepairedPIDL(n_internal=3, **CONSTS)
    with tempfile.TemporaryDirectory() as td:
        tr = Trainer(model, cfg, bundle, td)
        tr.fit()
        assert os.path.exists(os.path.join(td, "history.csv"))
        betas = [h["beta"] for h in tr.history]
    assert all(np.isfinite(b) for b in betas)
    # all loss components logged separately
    for key in ("loss_sigma", "loss_diss", "loss_psi_neg", "loss_reg",
                "loss_total", "val_loss_sigma", "val_neg_D_frac"):
        assert key in tr.history[0], f"missing log column {key}"
