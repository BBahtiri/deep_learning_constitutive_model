"""Deployment-grade stateful inference API for trained PIDL runs.

ConstitutiveSurrogate wraps a trained run directory (weights + scalers +
resolved config) and provides:

    surrogate = ConstitutiveSurrogate.from_run("experiments/<dir>")
    surrogate.initialize(conditions=[{"vnp": 5.0, "w": 0.0, "theta": 23.0}])
    out = surrogate.step(strain=0.001, dt=0.1)          # one-step update
    out = surrogate.rollout(strain_seq, dt_seq, conditions)  # full sequence
    surrogate.reset()

All physical units: strain = logarithmic strain (-), dt in s, theta in degC,
v_np in %, stress in MPa, psi in MPa (= MJ/m^3), D in MPa/s. Inference is
deterministic (no dropout), CPU-friendly, batch-capable, and never sees
stress labels (Config A has no stress input by construction).
"""

from __future__ import annotations

import json
import os

import numpy as np
import tensorflow as tf

from .data import FEATURE_NAMES, stretch_from_strain
from .scaling import FeatureScaler, TargetScale


class ConstitutiveSurrogate:
    def __init__(self, model, scaler: FeatureScaler, sig_scale: TargetScale,
                 cfg: dict, registry_info=None):
        self.model = model
        self.scaler = scaler
        self.sig_scale = sig_scale
        self.cfg = cfg
        self.strain_transform = cfg["data"]["strain_transform"]
        self._states = None
        self._env_row = None
        self._n = 0
        # --- release metadata (populated by from_pretrained) --------------
        self.model_name = registry_info.name if registry_info else None
        self.architecture_family = (registry_info.architecture_family
                                    if registry_info else
                                    cfg["model"].get("kind"))
        self.units = registry_info.units if registry_info else None
        self.validated_domain = (registry_info.validated_domain
                                 if registry_info else None)
        self.thermodynamic_guarantees = (registry_info.thermodynamic_guarantees
                                         if registry_info else None)
        self.reference_metrics = (registry_info.reference_metrics
                                  if registry_info else None)

    # ------------------------------------------------------------------
    @staticmethod
    def available_models() -> list:
        """Canonical identifiers of the released, selectable models."""
        from .model_registry import list_models

        return list_models()

    @staticmethod
    def model_info(model_name: str):
        """Full registry metadata for one released model."""
        from .model_registry import get_model_info

        return get_model_info(model_name)

    @classmethod
    def from_pretrained(cls, model_name: str = None) -> "ConstitutiveSurrogate":
        """Load a released model by its canonical name.

        The choice is explicit: 'paper_faithful' (repaired initial PIDL
        architecture), 'optimized_expint' (recommended default), or
        'strict_gsm' (D >= 0 by construction). Unknown names raise KeyError;
        a missing artifact raises FileNotFoundError - there is NO silent
        fallback to another model.
        """
        from .model_registry import (DEFAULT_MODEL, get_model_info,
                                     resolve_model_artifact)

        if model_name is None:
            model_name = DEFAULT_MODEL
        info = get_model_info(model_name)
        surrogate = cls.from_run(resolve_model_artifact(model_name))
        surrogate.model_name = info.name
        surrogate.architecture_family = info.architecture_family
        surrogate.units = info.units
        surrogate.validated_domain = info.validated_domain
        surrogate.thermodynamic_guarantees = info.thermodynamic_guarantees
        surrogate.reference_metrics = info.reference_metrics
        return surrogate

    # ------------------------------------------------------------------
    @classmethod
    def from_run(cls, run_dir: str) -> "ConstitutiveSurrogate":
        import sys

        scripts = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from train import build_model

        with open(os.path.join(run_dir, "config_resolved.json"),
                  encoding="utf-8") as f:
            cfg = json.load(f)
        scaler = FeatureScaler.load(os.path.join(run_dir, "feature_scaler.json"))
        sig_scale = TargetScale.load(os.path.join(run_dir, "target_scale.json"))
        dt_col = FEATURE_NAMES.index("dt")
        consts = dict(
            m_C=scaler.m_of("C"), s_C=scaler.s_of("C"),
            m_dt=scaler.m_of("dt"), s_dt=scaler.s_of("dt"),
            m_theta=scaler.m_of("theta"), s_theta=scaler.s_of("theta"),
            s_sigma=sig_scale.s, dt_ref=float(scaler.m[dt_col]),
        )
        model = build_model(cfg, consts)
        # build with a dummy forward pass, then load weights
        dummy = {
            "x": tf.zeros((1, 4, len(FEATURE_NAMES)), tf.float32),
            "lam": tf.ones((1, 4, 1), tf.float32),
        }
        _ = model(dummy)
        model.load_weights(os.path.join(run_dir, "weights_best.h5"))
        return cls(model, scaler, sig_scale, cfg)

    # ------------------------------------------------------------------
    def _features(self, strain, dt, conditions):
        """Assemble + normalize the [.., 5] feature block from physical
        values. strain: [..]; dt: [..]; conditions: list of dicts."""
        strain = np.asarray(strain, dtype=np.float64)
        lam = stretch_from_strain(strain, self.strain_transform)
        C = lam ** 2
        vnp = np.array([c["vnp"] for c in conditions], dtype=np.float64)
        w = np.array([c["w"] for c in conditions], dtype=np.float64)
        th = np.array([c["theta"] for c in conditions], dtype=np.float64)
        shp = strain.shape
        dt_arr = np.asarray(dt, dtype=np.float64)
        if dt_arr.ndim == 1 and len(shp) > 1 and dt_arr.shape[0] == shp[0]:
            dt_arr = dt_arr.reshape(-1, *([1] * (len(shp) - 1)))
        cols = np.stack([
            C, np.broadcast_to(dt_arr, shp),
            np.broadcast_to(vnp.reshape(-1, *([1] * (len(shp) - 1))), shp),
            np.broadcast_to(w.reshape(-1, *([1] * (len(shp) - 1))), shp),
            np.broadcast_to(th.reshape(-1, *([1] * (len(shp) - 1))), shp),
        ], axis=-1)
        return self.scaler.transform(cols).astype(np.float32), \
            lam.astype(np.float32)

    # ------------------------------------------------------------------
    def initialize(self, conditions: list[dict]) -> None:
        """Reset the latent state for a batch of environmental conditions."""
        self._env_row = list(conditions)
        self._n = len(conditions)
        self._states = None      # built lazily on first step
        self._step_layers = None

    def reset(self) -> None:
        if self._env_row is None:
            raise RuntimeError("initialize() before reset()")
        self.initialize(self._env_row)

    # ------------------------------------------------------------------
    def _encoder_cells(self):
        cells = []
        for layer in self.model.encoder:
            cells.append(layer.cell if hasattr(layer, "cell") else layer)
        return cells

    def step(self, strain, dt) -> dict:
        """One-step stateful update. strain: scalar or [batch]; dt: scalar
        or [batch] (seconds). Returns physical stress (and z) for this step."""
        if self.cfg["model"]["kind"] != "repaired_pidl":
            raise NotImplementedError(
                f"step() is implemented for the repaired_pidl family only; "
                f"'{self.cfg['model']['kind']}' supports rollout(...) "
                f"(full-sequence) inference.")
        if self._env_row is None:
            raise RuntimeError("call initialize(conditions) first")
        strain = np.atleast_1d(np.asarray(strain, dtype=np.float64))
        if strain.shape[0] != self._n:
            strain = np.broadcast_to(strain, (self._n,))
        x, lam = self._features(strain[:, None], np.asarray(dt), self._env_row)
        x = tf.constant(x[:, 0, :])                      # [B,5]
        lam_t = tf.constant(lam[:, 0:1])                 # [B,1]

        m = self.model
        env = m._env_features(x[:, None, :])[:, 0, :]
        dt_phys = m.m_dt + m.s_dt * x[:, 1:2]
        if getattr(m, "drop_dt_feature", False):
            feat = tf.concat([x[:, 0:1], env], axis=-1)
        else:
            feat = tf.concat([x[:, 0:1], x[:, 1:2], env], axis=-1)

        cells = self._encoder_cells()
        if self._states is None:
            self._states = []
            for i, cell in enumerate(cells):
                if getattr(m, "learned_z0", False) and i == 0:
                    self._states.append([net(env) for net in m.z0_net])
                else:
                    st = cell.get_initial_state(batch_size=self._n,
                                                dtype=tf.float32)
                    self._states.append(list(st) if isinstance(st, (list, tuple))
                                        else [st])
        h = feat
        new_states = []
        for cell, st in zip(cells, self._states):
            if m.rnn_kind == "expint":
                h = tf.concat([h, dt_phys], axis=-1)
            h, st2 = cell(h, st)
            new_states.append(list(st2) if isinstance(st2, (list, tuple))
                              else [st2])
        self._states = new_states

        zt = h
        for layer in m.z_net:
            zt = layer(zt)
        z = m.z_out(zt)                                   # [B,nz]

        Ctil = tf.identity(x[:, 0:1])
        with tf.GradientTape() as tape:
            tape.watch(Ctil)
            cond = tf.concat([z, env], axis=-1) if m.condition_energy else z
            y = m._energy_y(Ctil)
            y_ref = m._energy_y(tf.fill(tf.shape(Ctil), m.Ctil_ref))
            psi_hat = m.energy([y, cond]) - m.energy([y_ref, cond])
        dpsi = tape.gradient(psi_hat, Ctil)
        if dpsi is None:
            dpsi = tf.zeros_like(Ctil)
        S = 2.0 * (m.s_psi / m.s_C) * dpsi
        if m.stress_measure == "cauchy":
            sigma = S * lam_t ** 2
        elif m.stress_measure == "pk1":
            sigma = S * lam_t
        else:
            sigma = S
        return {"sigma": sigma.numpy()[:, 0],
                "psi": (m.s_psi * psi_hat).numpy()[:, 0],
                "z": z.numpy()}

    # ------------------------------------------------------------------
    def rollout(self, strain_seq, dt_seq, conditions: list[dict]) -> dict:
        """Vectorized full-sequence inference (no statefulness needed).

        strain_seq: [B,T] log strain; dt_seq: [B,T] or scalar; returns dict of
        numpy arrays in physical units."""
        strain_seq = np.atleast_2d(np.asarray(strain_seq, dtype=np.float64))
        B, T = strain_seq.shape
        dt = np.broadcast_to(np.asarray(dt_seq, dtype=np.float64),
                             strain_seq.shape)
        x, lam = self._features(strain_seq, dt, conditions)
        out = self.model({"x": tf.constant(x),
                          "lam": tf.constant(lam[..., None])}, training=False)
        return {k: np.asarray(v) for k, v in out.items()}

    # ------------------------------------------------------------------
    def benchmark(self, T: int = 1000, B: int = 10, repeats: int = 5) -> dict:
        """Inference-runtime benchmark (CPU)."""
        import time

        rng = np.random.default_rng(0)
        strain = np.cumsum(rng.normal(0, 1e-4, (B, T)), axis=1)
        conds = [{"vnp": 5.0, "w": 0.0, "theta": 23.0}] * B
        self.rollout(strain, 0.1, conds)  # warmup
        t0 = time.time()
        for _ in range(repeats):
            self.rollout(strain, 0.1, conds)
        dt_total = (time.time() - t0) / repeats
        return {"batch": B, "timesteps": T,
                "seconds_per_rollout": dt_total,
                "us_per_step_per_curve": 1e6 * dt_total / (B * T)}
