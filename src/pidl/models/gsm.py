"""Conditional multi-internal-variable generalized-standard-material model.

Structure (state-of-the-art extension, cf. docs/state_of_the_art_review.md):

    psi(C, z; env) = psi_eq(C; env) + sum_b psi_neq_b(C, z_b; env)

  * each branch energy is a PICNN, convex in (C~, z_b) jointly (generalized
    standard materials: convex free energy in the internal variables gives a
    well-posed relaxation problem); env conditioning is non-convex;
  * internal variables evolve by a *generalized gradient flow*

        z_b^{t+1} = z_b^t + dt * alpha * M_b(h^t) tau_b^t,
        tau_b = -dpsi_hat/dz_b,   M_b = L_b L_b^T + eps I  (PSD by construction)

    where L_b is a learned lower-triangular matrix produced by a recurrent
    encoder h^t conditioned on (C, dt, env) - i.e. a state- and
    environment-dependent quadratic dissipation potential
    phi*(tau) = 1/2 tau^T M tau >= 0.
  * alpha in (0,1] is a norm clip on dz (stability of the explicit Euler
    step); since dz stays parallel to M tau, the dissipation

        D = tau . dz/dt = alpha tau^T M tau >= 0   HOLDS BY CONSTRUCTION

    (hard constraint - no dissipation penalty needed; the ReLU(-D) loss is
    still computed for logging and asserts ~0).
  * stress: S = 2 dpsi/dC with the same corrected scaling chain as the
    repaired baseline (s_psi = s_sigma s_C / 2).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .energy import make_energy


class ConditionalGSM(keras.Model):
    def __init__(self, *,
                 n_branches: int = 3, z_per_branch: int = 2,
                 rnn: str = "gru", rnn_units: int = 30, rnn_layers: int = 1,
                 energy_hidden: int = 24, energy_layers: int = 2,
                 condition_energy: bool = True,
                 stress_measure: str = "cauchy",
                 dz_clip: float = 0.25,
                 m_C: float, s_C: float, m_dt: float, s_dt: float,
                 s_sigma: float, dt_ref: float,
                 m_theta: float = 20.0, s_theta: float = 40.0,  # accepted, unused
                 l2: float = 0.0, name: str = "conditional_gsm", **kw):
        super().__init__(name=name, **kw)
        self.nb = n_branches
        self.zb = z_per_branch
        self.condition_energy = condition_energy
        self.stress_measure = stress_measure
        self.dz_clip = float(dz_clip)

        self.m_C, self.s_C = float(m_C), float(s_C)
        self.m_dt, self.s_dt = float(m_dt), float(s_dt)
        self.s_sigma = float(s_sigma)
        self.s_psi = 0.5 * self.s_sigma * self.s_C
        self.d_scale = self.s_psi / float(dt_ref)
        self.Ctil_ref = (1.0 - self.m_C) / self.s_C

        rnn_cls = keras.layers.GRU if rnn == "gru" else keras.layers.LSTM
        self.encoder = [rnn_cls(rnn_units, return_sequences=True,
                                name=f"gsm_enc{i}") for i in range(rnn_layers)]
        ltri = self.zb * (self.zb + 1) // 2
        self.mob_out = keras.layers.Dense(self.nb * ltri, name="mobility",
                                          bias_initializer=keras.initializers.Constant(-1.0))
        self.psi_eq = make_energy("picnn", energy_hidden, energy_layers,
                                  l2=l2, name="psi_eq")
        self.psi_neq = [make_energy("picnn", energy_hidden, energy_layers,
                                    l2=l2, name=f"psi_neq{b}")
                        for b in range(self.nb)]
        self._tril_idx = np.tril_indices(self.zb)

    # -- energy helpers -----------------------------------------------------
    def _psi_hat_total(self, Ctil, z, env):
        """Anchored total energy psi_hat(C~, z, env); z: [B,T,nb*zb]."""
        cond = env if self.condition_energy else tf.zeros_like(env[..., :1])
        ref = tf.fill(tf.shape(Ctil), self.Ctil_ref)
        psi = self.psi_eq([Ctil, cond]) - self.psi_eq([ref, cond])
        for b in range(self.nb):
            zb = z[..., b * self.zb:(b + 1) * self.zb]
            ycat = tf.concat([Ctil, zb], axis=-1)
            yref = tf.concat([ref, zb], axis=-1)
            psi += self.psi_neq[b]([ycat, cond]) - self.psi_neq[b]([yref, cond])
        return psi

    def _mobility(self, mob_flat):
        """Build per-branch PSD mobility matrices from flat encoder output.

        mob_flat: [B, nb*ltri] -> M: [B, nb, zb, zb] PSD.
        """
        B = tf.shape(mob_flat)[0]
        ltri = self.zb * (self.zb + 1) // 2
        ms = []
        for b in range(self.nb):
            flat = mob_flat[:, b * ltri:(b + 1) * ltri]
            L = tf.zeros((B, self.zb, self.zb), dtype=mob_flat.dtype)
            rows = self._tril_idx[0]
            cols = self._tril_idx[1]
            idx = tf.stack([
                tf.repeat(tf.range(B), len(rows)),
                tf.tile(tf.constant(rows, dtype=tf.int32), [B]),
                tf.tile(tf.constant(cols, dtype=tf.int32), [B]),
            ], axis=1)
            L = tf.tensor_scatter_nd_update(L, idx, tf.reshape(flat, [-1]))
            # softplus on the diagonal for strictly positive definiteness
            diag = tf.linalg.diag_part(L)
            L = tf.linalg.set_diag(L, tf.nn.softplus(diag) + 1e-4)
            ms.append(tf.matmul(L, L, transpose_b=True))
        return tf.stack(ms, axis=1)  # [B, nb, zb, zb]

    # -- forward -------------------------------------------------------------
    def call(self, inputs, training=False):
        x = inputs["x"]                       # [B,T,5] normalized
        lam = inputs["lam"]                   # [B,T,1]
        B = tf.shape(x)[0]
        T = x.shape[1]
        if T is None:
            raise ValueError("ConditionalGSM requires a static sequence length")

        h = x
        for cell in self.encoder:
            h = cell(h, training=training)
        mob_flat = self.mob_out(h)            # [B,T,nb*ltri]

        Ctil = x[..., 0:1]
        env = x[..., 2:5]
        dt_phys = self.m_dt + self.s_dt * x[..., 1:2]

        nz = self.nb * self.zb
        z_t = tf.zeros((B, nz), dtype=x.dtype)
        z_seq = [z_t]
        # explicit Euler gradient-flow integration (graph-unrolled)
        for t in range(T - 1):
            c_t = Ctil[:, t, :]
            e_t = env[:, t, :]
            with tf.GradientTape() as tape:
                tape.watch(z_t)
                psi_t = self._psi_hat_total(c_t, z_t, e_t)
            tau = -tape.gradient(psi_t, z_t)              # [B,nz]
            M = self._mobility(mob_flat[:, t, :])         # [B,nb,zb,zb]
            tau_b = tf.reshape(tau, (B, self.nb, self.zb, 1))
            dz_dir = tf.reshape(tf.matmul(M, tau_b), (B, nz))
            dz = dt_phys[:, t + 1, :] * dz_dir
            # norm clip preserving direction => D >= 0 still holds
            nrm = tf.norm(dz, axis=-1, keepdims=True)
            scale = tf.minimum(1.0, self.dz_clip / (nrm + 1e-12))
            z_t = z_t + dz * scale
            z_seq.append(z_t)
        z = tf.stack(z_seq, axis=1)                       # [B,T,nz]

        # vectorized energy/stress/dissipation along the trajectory
        Ctil_psi = tf.identity(Ctil)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(Ctil_psi)
            tape.watch(z)
            psi_hat = self._psi_hat_total(Ctil_psi, z, env)
        dpsi_dCtil = tape.gradient(psi_hat, Ctil_psi)
        tau_seq = -tape.gradient(psi_hat, z)
        del tape

        S = 2.0 * (self.s_psi / self.s_C) * dpsi_dCtil
        if self.stress_measure == "cauchy":
            sigma = S * lam ** 2
        elif self.stress_measure == "pk1":
            sigma = S * lam
        else:
            sigma = S

        dz_seq = z[:, 1:, :] - z[:, :-1, :]
        zdot = dz_seq / tf.maximum(dt_phys[:, 1:, :], 1e-8)
        # D with tau at interval START (the construction point) - >= 0 by design
        D = self.s_psi * tf.reduce_sum(tau_seq[:, :-1, :] * zdot,
                                       axis=-1, keepdims=True)

        return {"sigma": sigma, "S": S, "psi": self.s_psi * psi_hat,
                "psi_hat": psi_hat, "D": D, "z": z, "tau": tau_seq}
