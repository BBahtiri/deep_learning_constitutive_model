"""Shared fixture for the inference-API test files: builds a tiny trained-like
run directory (weights + scalers + config) without long training."""

import json
import os

import numpy as np
import pytest
import tensorflow as tf

from pidl.data import FEATURE_NAMES
from pidl.scaling import FeatureScaler, TargetScale


def make_tiny_run(tmpdir, rnn="lstm", **model_overrides):
    from pidl.models import RepairedPIDL

    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    # synthetic scaler stats representative of the real data
    x_fit = np.zeros((2, 8, 5))
    x_fit[..., 0] = rng.uniform(1.0, 1.12, (2, 8))     # C
    x_fit[..., 1] = rng.uniform(0.7, 1.4, (2, 8))      # dt
    x_fit[..., 2] = [[0.0] * 8, [10.0] * 8]            # vnp
    x_fit[..., 3] = [[0.0] * 8, [1.0] * 8]             # w
    x_fit[..., 4] = [[-20.0] * 8, [60.0] * 8]          # theta
    scaler = FeatureScaler().fit(x_fit, feature_names=FEATURE_NAMES)
    sig = TargetScale().fit(np.array([80.0]))

    model_cfg = dict(kind="repaired_pidl", n_internal=3, rnn=rnn,
                     rnn_units=8, rnn_layers=2, z_hidden=8, z_layers=1,
                     energy="picnn", energy_hidden=8, energy_layers=2,
                     condition_energy=True, energy_inputs="C",
                     stress_measure="cauchy", use_temperature=True, l2=0.0,
                     **model_overrides)
    cfg = {"seed": 0, "data": {"strain_transform": "log", "seq_len": 8,
                               "train_dir": "", "val_dir": ""},
           "model": model_cfg, "training": {}, "output": {"base_dir": ""}}
    consts = dict(m_C=scaler.m_of("C"), s_C=scaler.s_of("C"),
                  m_dt=scaler.m_of("dt"), s_dt=scaler.s_of("dt"),
                  m_theta=scaler.m_of("theta"), s_theta=scaler.s_of("theta"),
                  s_sigma=sig.s, dt_ref=1.0)
    kw = dict(model_cfg)
    kw.pop("kind")
    model = RepairedPIDL(**kw, **consts)
    _ = model({"x": tf.zeros((1, 4, 5)), "lam": tf.ones((1, 4, 1))})

    run = str(tmpdir)
    model.save_weights(os.path.join(run, "weights_best.h5"))
    scaler.save(os.path.join(run, "feature_scaler.json"))
    sig.save(os.path.join(run, "target_scale.json"))
    with open(os.path.join(run, "config_resolved.json"), "w") as f:
        json.dump(cfg, f)
    return run


@pytest.fixture(params=["lstm", "expint", "expint_dtfree"])
def tiny_run(request, tmp_path):
    if request.param == "expint_dtfree":
        return make_tiny_run(tmp_path, rnn="expint",
                             drop_dt_feature=True), "expint"
    return make_tiny_run(tmp_path, rnn=request.param), request.param
