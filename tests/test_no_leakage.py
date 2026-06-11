"""Leakage prevention: train-only scalers, no stress input in Config A,
temperature actually consumed, closed-loop autoregression, split overlap."""

import os

import numpy as np
import pytest
import tensorflow as tf

from test_chain_rule import CONSTS, make_inputs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAS_DATA = os.path.isdir(os.path.join(REPO, "data_experiments_train"))


@pytest.mark.skipif(not HAS_DATA, reason="experimental data not present")
def test_scaler_train_only():
    from pidl.data import FEATURE_NAMES, build_dataset, load_directory
    from pidl.scaling import FeatureScaler
    from pidl.training import prepare_data

    cfg = {"data": {"seq_len": 100, "strain_transform": "log",
                    "dt_mode": "physical"}}
    b = prepare_data(cfg, os.path.join(REPO, "data_experiments_train"),
                     os.path.join(REPO, "data_experiments_validation"))
    ref = FeatureScaler().fit(b.train_ds.x, feature_names=FEATURE_NAMES)
    np.testing.assert_allclose(b.scaler.m, ref.m)
    np.testing.assert_allclose(b.scaler.s, ref.s)
    # validation stats differ (5% vnp, 50C present) -> scaler must NOT match them
    val_fit = FeatureScaler().fit(b.val_ds.x, feature_names=FEATURE_NAMES)
    assert not np.allclose(val_fit.m, b.scaler.m)
    # validation data normalized with train stats may exceed [-1, 1] - allowed
    assert b.sig_scale.s == np.abs(b.train_ds.sigma).max()


@pytest.mark.skipif(not HAS_DATA, reason="experimental data not present")
def test_split_overlap_raises():
    from pidl.training import prepare_data

    cfg = {"data": {"seq_len": 50, "strain_transform": "log"}}
    with pytest.raises(ValueError, match="leakage"):
        prepare_data(cfg, os.path.join(REPO, "data_experiments_train"),
                     os.path.join(REPO, "data_experiments_validation"),
                     train_names=["epoxy_1_1_1"], val_names=["epoxy_1_1_1"])


def test_temperature_is_consumed():
    """d(sigma)/d(theta) must be nonzero when use_temperature=True and
    exactly zero when False (ablation #2 wiring)."""
    from pidl.models import RepairedPIDL

    for use_t, expect_nonzero in ((True, True), (False, False)):
        tf.keras.utils.set_random_seed(3)
        model = RepairedPIDL(n_internal=4, **CONSTS, use_temperature=use_t)
        inputs, _ = make_inputs(B=2, T=10, seed=2)
        x = tf.Variable(inputs["x"])
        with tf.GradientTape() as tape:
            out = model({"x": x, "lam": inputs["lam"]})
            s = tf.reduce_sum(tf.abs(out["sigma"]))
        g = tape.gradient(s, x)
        g_theta = float(tf.reduce_max(tf.abs(g[..., 4])))
        if expect_nonzero:
            assert g_theta > 1e-8, "temperature input has no effect!"
        else:
            assert g_theta == 0.0


def test_no_stress_input_config_a():
    from pidl.data import FEATURE_NAMES

    assert "sigma" not in FEATURE_NAMES and "stress" not in FEATURE_NAMES
    assert FEATURE_NAMES == ["C", "dt", "vnp", "w", "theta"]


def test_autoregressive_closed_loop_no_teacher():
    """Closed-loop prediction must not depend on any measured stress."""
    from pidl.models import AutoregressiveRNN

    tf.keras.utils.set_random_seed(1)
    model = AutoregressiveRNN(s_sigma=50.0)
    inputs, _ = make_inputs(B=2, T=15, seed=6)
    _ = model({"x": inputs["x"],
               "sigma_prev": tf.zeros((2, 15, 1))})  # build
    a = model.predict_closed_loop({"x": inputs["x"]})["sigma"]
    b = model.predict_closed_loop({"x": inputs["x"]})["sigma"]
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0)
    # teacher-forced pass with random "measured" stress differs from
    # closed loop -> confirms the closed loop is genuinely autonomous
    fake = tf.random.normal((2, 15, 1))
    c = model({"x": inputs["x"], "sigma_prev": fake})["sigma"]
    assert not np.allclose(np.asarray(a), np.asarray(c))
