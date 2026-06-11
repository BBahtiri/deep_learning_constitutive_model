"""Training engine: data preparation, custom loops, adaptive physics weight.

Loss (paper Eq. 30 with corrections):
    L = L_sigma + beta * L_d + w_psi * L_psineg + L_reg
    L_sigma : MAE or Huber on sigma/s_sigma, optional per-curve weights
    L_d     : mean(ReLU(-D)) / d_scale   (== 0 by construction for the GSM)
    L_psineg: mean(ReLU(-psi_hat))      (reference anchoring is exact, so the
              reference-state loss of the paper is identically zero; logged)
    beta    : adaptive rule of Eqs. (31)-(32) or fixed (config)

Every term is logged separately per epoch (paper-to-code item 6.5).
"""

from __future__ import annotations

import os

import numpy as np
import tensorflow as tf

from .data import FEATURE_NAMES, build_dataset, load_directory
from .scaling import FeatureScaler, TargetScale
from .utils import get_logger, save_json

log = get_logger("pidl.training")


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------

class DataBundle(dict):
    """dict with attribute access for tensors + scalers + metadata."""

    __getattr__ = dict.__getitem__


def prepare_data(cfg: dict, train_dir: str, val_dir: str,
                 train_names=None, val_names=None) -> DataBundle:
    """Load, resample, scale. Scalers are fitted on the TRAIN split only.

    train_names / val_names allow leave-one-condition-out re-splits across
    both directories (split protocol B) without touching the scaler contract.
    """
    d = cfg["data"]
    exps = {e.name: e for e in
            load_directory(train_dir) + load_directory(val_dir)}
    if train_names is None:
        train_names = sorted(e.name for e in load_directory(train_dir))
    if val_names is None:
        val_names = sorted(e.name for e in load_directory(val_dir))
    overlap = set(train_names) & set(val_names)
    if overlap:
        raise ValueError(f"Split leakage: {overlap}")

    kw = dict(seq_len=d["seq_len"], strain_transform=d["strain_transform"],
              kinematics="C", dt_mode=d.get("dt_mode", "physical"))
    train = build_dataset([exps[n] for n in train_names], **kw)
    val = build_dataset([exps[n] for n in val_names], **kw)

    scaler = FeatureScaler().fit(train.x, feature_names=FEATURE_NAMES)
    sig_scale = TargetScale().fit(train.sigma)

    def tensors(ds):
        return {
            "x": tf.constant(scaler.transform(ds.x), tf.float32),
            "lam": tf.constant(ds.lam[..., None], tf.float32),
            "sigma": tf.constant(ds.sigma[..., None], tf.float32),
            "sigma_til": tf.constant(
                sig_scale.transform(ds.sigma)[..., None], tf.float32),
        }

    dt_col = FEATURE_NAMES.index("dt")
    return DataBundle(
        train=tensors(train), val=tensors(val),
        train_ds=train, val_ds=val,
        scaler=scaler, sig_scale=sig_scale,
        consts=dict(
            m_C=scaler.m_of("C"), s_C=scaler.s_of("C"),
            m_dt=scaler.m_of("dt"), s_dt=scaler.s_of("dt"),
            m_theta=scaler.m_of("theta"), s_theta=scaler.s_of("theta"),
            s_sigma=sig_scale.s,
            dt_ref=float(np.median(train.x[..., dt_col])),
        ),
    )


def curve_weights(sigma: np.ndarray, mode: str, s_sigma: float) -> np.ndarray:
    """Per-curve weights for the supervised loss.

    'inv_peak': curves are weighted by s_sigma / max|sigma_curve| so that
    soft high-temperature loops (peak ~13 MPa) are not drowned by stiff
    low-temperature loops (peak ~80 MPa)."""
    n = sigma.shape[0]
    if mode == "none":
        return np.ones(n, dtype=np.float32)
    if mode == "inv_peak":
        peaks = np.abs(sigma).max(axis=(1,) + tuple(range(2, sigma.ndim)))
        w = s_sigma / np.maximum(peaks, 1e-6)
        return (w * n / w.sum()).astype(np.float32)
    raise ValueError(mode)


def timestep_weights(lam: np.ndarray, unloading_weight: float = 1.0,
                     cycle_ramp: float = 0.0) -> np.ndarray:
    """Per-timestep loss weights [n, T, 1] (hypotheses H3/H4).

    unloading_weight > 1 emphasises unloading branches (residual-strain
    region carries the largest residuals); cycle_ramp > 0 ramps the weight
    linearly 1 -> 1+ramp over the sequence (late-cycle softening errors grow
    with cycle index). Weights are normalized to mean 1."""
    n, T = lam.shape
    w = np.ones((n, T), dtype=np.float32)
    if unloading_weight != 1.0:
        d = np.gradient(np.log(lam), axis=1)
        w[d < 0] *= float(unloading_weight)
    if cycle_ramp > 0:
        w *= (1.0 + cycle_ramp * np.linspace(0.0, 1.0, T))[None, :]
    w *= w.size / w.sum()
    return w[..., None]


# --------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------

class Trainer:
    def __init__(self, model, cfg: dict, bundle: DataBundle, outdir: str):
        self.model = model
        self.cfg = cfg
        self.b = bundle
        self.outdir = outdir
        t = cfg["training"]
        self.loss_kind = t.get("loss", "mae")
        self.huber_delta = float(t.get("huber_delta", 0.05))
        self.w_psi = float(t.get("w_psi_neg", 1.0))
        self.clipnorm = float(t.get("clipnorm", 1.0))
        self.beta = tf.Variable(float(t.get("beta0", 1.0)), trainable=False)
        self.adaptive = t.get("adaptive_beta", True)
        self.alpha0 = float(t.get("alpha0", 0.2))
        self.alpha_min = float(t.get("alpha_min", 0.05))
        self.update_freq = int(t.get("beta_update_freq", 20))
        self.epochs = int(t["epochs"])
        self.patience = int(t.get("patience", 400))
        self.batch_size = int(t.get("batch_size", 0)) or None  # None = full batch

        lr = float(t["learning_rate"])
        n_curves = bundle.train_ds.sigma.shape[0]
        steps_per_epoch = max(1, int(np.ceil(
            n_curves / (self.batch_size or n_curves))))
        if t.get("scheduler", "exponential") == "cosine":
            schedule = tf.keras.optimizers.schedules.CosineDecay(
                lr, decay_steps=self.epochs * steps_per_epoch, alpha=0.05)
        else:
            schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                lr, decay_steps=int(t.get("decay_steps", 2000)),
                decay_rate=float(t.get("decay_rate", 0.9)))
        opt_name = t.get("optimizer", "nadam").lower()
        opt_cls = {"adam": tf.keras.optimizers.Adam,
                   "nadam": tf.keras.optimizers.Nadam}[opt_name]
        self.opt = opt_cls(learning_rate=schedule)

        w = curve_weights(bundle.train_ds.sigma,
                          t.get("curve_weighting", "none"),
                          bundle.consts["s_sigma"])[:, None, None]
        wt = timestep_weights(bundle.train_ds.lam,
                              float(t.get("unloading_weight", 1.0)),
                              float(t.get("cycle_ramp", 0.0)))
        self.w_train = tf.constant(w * wt, tf.float32)   # [n, T, 1]
        self.history = []
        self._build_steps()

    # -- losses ----------------------------------------------------------
    def _sup_loss(self, target_til, pred_til, w):
        err = target_til - pred_til
        if self.loss_kind == "huber":
            d = self.huber_delta
            ae = tf.abs(err)
            per = tf.where(ae <= d, 0.5 * tf.square(err) / d, ae - 0.5 * d)
        else:
            per = tf.abs(err)
        return tf.reduce_mean(per * w)

    def _build_steps(self):
        model, w_psi = self.model, self.w_psi
        d_scale = getattr(model, "d_scale", 1.0)

        @tf.function
        def train_step(inputs, target_til, w, beta):
            with tf.GradientTape() as tape:
                out = model(inputs, training=True)
                pred_til = out["sigma"] / model.s_sigma
                l_sig = self._sup_loss(target_til, pred_til, w)
                l_d = tf.reduce_mean(tf.nn.relu(-out["D"])) / d_scale
                l_psi = tf.reduce_mean(tf.nn.relu(-out["psi_hat"]))
                l_reg = tf.add_n(model.losses) if model.losses else 0.0
                total = l_sig + beta * l_d + w_psi * l_psi + l_reg
            grads = tape.gradient(total, model.trainable_variables)
            grads, gnorm = tf.clip_by_global_norm(grads, self.clipnorm)
            self.opt.apply_gradients(zip(grads, model.trainable_variables))
            return {"loss_sigma": l_sig, "loss_diss": l_d, "loss_psi_neg": l_psi,
                    "loss_reg": l_reg, "loss_total": total, "grad_norm": gnorm}

        @tf.function
        def eval_step(inputs, target_til):
            out = model(inputs, training=False)
            pred_til = out["sigma"] / model.s_sigma
            l_sig = tf.reduce_mean(tf.abs(target_til - pred_til))
            d = out["D"]
            return {
                "val_loss_sigma": l_sig,
                "val_neg_D_frac": tf.reduce_mean(
                    tf.cast(d < 0, tf.float32)),
                "val_min_D": tf.reduce_min(d),
                "val_psi_neg_frac": tf.reduce_mean(
                    tf.cast(out["psi_hat"] < -1e-9, tf.float32)),
            }

        @tf.function
        def grad_stats(inputs, target_til, w, beta):
            """Adaptive beta, paper Eqs. (31)-(32)."""
            with tf.GradientTape(persistent=True) as tape:
                out = model(inputs, training=True)
                pred_til = out["sigma"] / model.s_sigma
                l_sig = self._sup_loss(target_til, pred_til, w)
                l_d_w = beta * (tf.reduce_mean(tf.nn.relu(-out["D"])) / d_scale)
            gs = tape.gradient(l_sig, model.trainable_variables)
            gd = tape.gradient(l_d_w, model.trainable_variables)
            del tape
            gs_max = tf.reduce_max(tf.stack(
                [tf.reduce_max(tf.abs(g)) for g in gs if g is not None]))
            gd_all = [tf.reshape(tf.abs(g), [-1]) for g in gd if g is not None]
            gd_mean = (tf.reduce_mean(tf.concat(gd_all, 0))
                       if gd_all else tf.constant(0.0))
            return gs_max, gd_mean

        self.train_step, self.eval_step, self.grad_stats = \
            train_step, eval_step, grad_stats

    # -- main loop ----------------------------------------------------------
    def fit(self):
        b = self.b
        tr, va = b.train, b.val
        target = tr["sigma_til"]
        inputs = {k: tr[k] for k in ("x", "lam")}
        val_inputs = {k: va[k] for k in ("x", "lam")}
        best = np.inf
        best_epoch = -1
        ckpt = os.path.join(self.outdir, "weights_best.h5")
        n = int(target.shape[0])
        bs = self.batch_size or n

        for epoch in range(self.epochs):
            alpha = max(self.alpha_min,
                        self.alpha0 * (self.alpha_min / self.alpha0)
                        ** (epoch / max(self.epochs - 1, 1)))
            # adaptive beta update
            if (self.adaptive and epoch % self.update_freq == 0 and epoch > 0):
                gs_max, gd_mean = self.grad_stats(inputs, target,
                                                  self.w_train, self.beta)
                if gd_mean > 1e-12:
                    beta_hat = gs_max / gd_mean
                    new_beta = (1 - alpha) * self.beta + alpha * tf.minimum(
                        beta_hat, 1e4)
                    self.beta.assign(new_beta)

            # mini-batch or full-batch pass
            if bs >= n:
                logs = self.train_step(inputs, target, self.w_train, self.beta)
            else:
                idx = np.random.permutation(n)
                logs = None
                for k0 in range(0, n, bs):
                    sel = idx[k0:k0 + bs]
                    bi = {k: tf.gather(inputs[k], sel) for k in inputs}
                    logs = self.train_step(bi, tf.gather(target, sel),
                                           tf.gather(self.w_train, sel),
                                           self.beta)
            ev = self.eval_step(val_inputs, va["sigma_til"])
            row = {k: float(v) for k, v in {**logs, **ev}.items()}
            row.update(epoch=epoch, beta=float(self.beta.numpy()), alpha=alpha)
            self.history.append(row)

            if row["val_loss_sigma"] < best - 1e-7:
                best = row["val_loss_sigma"]
                best_epoch = epoch
                self.model.save_weights(ckpt)
            if epoch % 50 == 0 or epoch == self.epochs - 1:
                log.info(
                    "ep %d L_sig %.4f L_d %.3e psi<0 %.3e beta %.2f "
                    "| val %.4f (best %.4f @%d) negD %.3f",
                    epoch, row["loss_sigma"], row["loss_diss"],
                    row["loss_psi_neg"], row["beta"], row["val_loss_sigma"],
                    best, best_epoch, row["val_neg_D_frac"])
            if epoch - best_epoch > self.patience:
                log.info("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                break

        # restore best
        self.model.load_weights(ckpt)
        self._save_artifacts(best, best_epoch)
        return self.history

    def _save_artifacts(self, best, best_epoch):
        import pandas as pd

        pd.DataFrame(self.history).to_csv(
            os.path.join(self.outdir, "history.csv"), index=False)
        self.b.scaler.save(os.path.join(self.outdir, "feature_scaler.json"))
        self.b.sig_scale.save(os.path.join(self.outdir, "target_scale.json"))
        save_json({"best_val_loss_sigma": best, "best_epoch": best_epoch,
                   "epochs_run": len(self.history),
                   "s_sigma": self.b.consts["s_sigma"],
                   "best_val_MAE_MPa": best * self.b.consts["s_sigma"]},
                  os.path.join(self.outdir, "train_summary.json"))
        save_json(self.cfg, os.path.join(self.outdir, "config_resolved.json"))


# --------------------------------------------------------------------------
# autoregressive trainer (Config B) - teacher forcing + closed-loop eval
# --------------------------------------------------------------------------

class ARTrainer:
    def __init__(self, model, cfg, bundle, outdir):
        self.model, self.cfg, self.b, self.outdir = model, cfg, bundle, outdir
        t = cfg["training"]
        self.epochs = int(t["epochs"])
        self.patience = int(t.get("patience", 400))
        # closed-loop validation is a sequential T-step rollout; run it every
        # k epochs only (and graph-compiled) to keep wall-clock sane on CPU
        self.val_every = int(t.get("val_every", 10))
        schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            float(t["learning_rate"]), int(t.get("decay_steps", 2000)),
            float(t.get("decay_rate", 0.9)))
        self.opt = tf.keras.optimizers.Nadam(schedule)
        self.clipnorm = float(t.get("clipnorm", 1.0))
        self.history = []

    @staticmethod
    def shifted_prev(sig_til):
        return tf.concat([tf.zeros_like(sig_til[:, :1, :]),
                          sig_til[:, :-1, :]], axis=1)

    def fit(self):
        b = self.b
        x_tr, y_tr = b.train["x"], b.train["sigma_til"]
        x_va, y_va = b.val["x"], b.val["sigma_til"]
        prev_tr = self.shifted_prev(y_tr)
        model = self.model

        @tf.function
        def step():
            with tf.GradientTape() as tape:
                out = model({"x": x_tr, "sigma_prev": prev_tr}, training=True)
                loss = tf.reduce_mean(tf.abs(y_tr - out["sigma_til"]))
                if model.losses:
                    loss += tf.add_n(model.losses)
            grads = tape.gradient(loss, model.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, self.clipnorm)
            self.opt.apply_gradients(zip(grads, model.trainable_variables))
            return loss

        closed_loop = tf.function(
            lambda xx: model.predict_closed_loop({"x": xx})["sigma_til"])

        best, best_epoch = np.inf, -1
        ckpt = os.path.join(self.outdir, "weights_best.h5")
        for epoch in range(self.epochs):
            loss = float(step())
            row = {"epoch": epoch, "loss_sigma": loss}
            if epoch % self.val_every == 0 or epoch == self.epochs - 1:
                # closed-loop validation (the honest metric)
                vl = float(tf.reduce_mean(tf.abs(y_va - closed_loop(x_va))))
                row["val_loss_sigma_closed_loop"] = vl
                if vl < best - 1e-7:
                    best, best_epoch = vl, epoch
                    model.save_weights(ckpt)
                if epoch % (self.val_every * 5) == 0:
                    log.info("AR ep %d teacher %.4f closed-loop val %.4f "
                             "(best %.4f)", epoch, loss, vl, best)
                if epoch - best_epoch > self.patience:
                    break
            self.history.append(row)
        model.load_weights(ckpt)
        import pandas as pd
        pd.DataFrame(self.history).to_csv(
            os.path.join(self.outdir, "history.csv"), index=False)
        save_json({"best_val_loss_sigma": best, "best_epoch": best_epoch},
                  os.path.join(self.outdir, "train_summary.json"))
        return self.history
