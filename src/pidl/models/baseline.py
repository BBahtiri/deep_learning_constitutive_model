"""Repaired PIDL baseline (Configuration A - thermodynamic latent-state model).

Faithful, corrected implementation of the paper's architecture (Fig. 2):

    RNN encoder (LSTM/GRU)  x~  ->  h          (Eq. 23)   [temperature INCLUDED]
    z-network               h   ->  z          (Eq. 24, swish + linear)
    energy network (PICNN)  [C~ ; z, env] -> psi~          (Eqs. 25, 28-29)
    stress  S = 2 dpsi/dC  via automatic differentiation   (Eq. 9)
    dissipation D = -sum_a dpsi/dz_a * zdot_a, zdot = dz/dt (Eqs. 7, 26)

Corrected scaling chain (docs/paper_to_code_mapping.md items 3.1/3.3/4.3):

    C~ = (C - m_C)/s_C,  psi_phys = s_psi * psi_hat,
    psi_hat(C~, z, e) = psi_raw(C~, z, e) - psi_raw(C~_ref, z, e)   (psi(C=I)=0)
    S_phys = 2 dpsi_phys/dC = 2 (s_psi/s_C) dpsi_hat/dC~            [MPa]
    sigma  = lambda^2 S (Cauchy, J=1)  |  P = lambda S (PK1)  |  S (PK2)
    D_phys = -s_psi sum_a (dpsi_hat/dz_a) (dz_a/dt_phys)            [MPa/s]

The free-energy scale is chosen as s_psi = s_sigma * s_C / 2 so that the raw
network gradient dpsi_hat/dC~ is O(1) when stress is O(s_sigma); the stress
used in the supervised loss is sigma/s_sigma (purely multiplicative, zero
maps to zero).

Partial derivatives: the gradient of psi w.r.t. C~ is taken at the *watched
intermediate tensor* feeding only the energy network, so the indirect
dependence of z on C through the RNN is - correctly - not part of the stress
(partial, not total, derivative). Same for dpsi/dz.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from .energy import make_energy


def _make_rnn(kind: str, units: int, layers: int, dropout: float = 0.0,
              l2: float = 0.0):
    from .cells import ExpIntCell

    cells = []
    for i in range(layers):
        if kind == "lstm":
            cells.append(keras.layers.LSTM(units, return_sequences=True,
                                           dropout=dropout,
                                           name=f"enc_lstm{i}"))
        elif kind == "gru":
            cells.append(keras.layers.GRU(units, return_sequences=True,
                                          dropout=dropout,
                                          name=f"enc_gru{i}"))
        elif kind == "expint":
            cells.append(keras.layers.RNN(ExpIntCell(units, l2=l2),
                                          return_sequences=True,
                                          name=f"enc_expint{i}"))
        else:
            raise ValueError(f"Unknown rnn kind {kind}")
    return cells


class RepairedPIDL(keras.Model):
    """Configuration A: no measured stress anywhere in the inputs."""

    def __init__(self, *,
                 n_internal: int = 8,
                 rnn: str = "lstm", rnn_units: int = 30, rnn_layers: int = 2,
                 z_hidden: int = 30, z_layers: int = 2,
                 energy: str = "picnn", energy_hidden: int = 30,
                 energy_layers: int = 2,
                 condition_energy: bool = True,
                 energy_inputs: str = "C",          # C | invariants_iso
                 stress_measure: str = "cauchy",    # cauchy | pk1 | pk2
                 use_temperature: bool = True,      # ablation #2
                 temp_rep: str = "normalized",      # normalized|inv_kelvin|both (H2)
                 learned_z0: bool = False,          # env-conditioned init (H6)
                 z_l2: float = 0.0,                 # latent activity reg (H1)
                 rnn_dropout: float = 0.0,
                 drop_dt_feature: bool = False,     # H7: expint gets dt
                                                    # structurally; the
                                                    # normalized dt~ feature is
                                                    # redundant and goes OOD
                                                    # under re-discretization
                 m_C: float, s_C: float, m_dt: float, s_dt: float,
                 s_sigma: float, dt_ref: float,
                 m_theta: float = 20.0, s_theta: float = 40.0,
                 l2: float = 0.0,
                 name: str = "repaired_pidl", **kw):
        super().__init__(name=name, **kw)
        self.n_internal = n_internal
        self.condition_energy = condition_energy
        self.energy_inputs = energy_inputs
        self.stress_measure = stress_measure
        self.use_temperature = use_temperature
        self.temp_rep = temp_rep
        self.learned_z0 = learned_z0
        self.z_l2 = float(z_l2)
        self.rnn_kind = rnn
        self.drop_dt_feature = bool(drop_dt_feature)
        self.m_theta, self.s_theta = float(m_theta), float(s_theta)

        # ---- scaling constants (python floats baked into the graph) -------
        self.m_C, self.s_C = float(m_C), float(s_C)
        self.m_dt, self.s_dt = float(m_dt), float(s_dt)
        self.s_sigma = float(s_sigma)
        self.s_psi = 0.5 * self.s_sigma * self.s_C          # documented choice
        self.d_scale = self.s_psi / float(dt_ref)           # [MPa/s] reference
        self.Ctil_ref = (1.0 - self.m_C) / self.s_C         # C = I -> C~_ref

        # ---- layers ---------------------------------------------------------
        reg = keras.regularizers.l2(l2) if l2 else None
        self.encoder = _make_rnn(rnn, rnn_units, rnn_layers,
                                 dropout=rnn_dropout, l2=l2)
        self.z_net = [keras.layers.Dense(z_hidden, activation="swish",
                                         kernel_regularizer=reg,
                                         name=f"znn{i}") for i in range(z_layers)]
        self.z_out = keras.layers.Dense(n_internal, name="z_out",
                                        kernel_regularizer=reg)
        self.energy = make_energy(energy, energy_hidden, energy_layers, l2=l2)
        if learned_z0:
            # env-conditioned initial state for the FIRST encoder layer (H6):
            # LSTM needs [h0, c0]; GRU/expint need [s0]
            n_states = 2 if rnn == "lstm" else 1
            self.z0_net = [keras.layers.Dense(rnn_units, activation="tanh",
                                              kernel_regularizer=reg,
                                              name=f"z0_{j}")
                           for j in range(n_states)]

    # ------------------------------------------------------------------
    def _energy_y(self, Ctil):
        """Convex-path input of the energy net, built from normalized C inside
        the gradient tape (chain rule handled by AD)."""
        if self.energy_inputs == "C":
            return Ctil
        if self.energy_inputs == "invariants_iso":
            C = self.m_C + self.s_C * Ctil                    # physical C
            lam = tf.sqrt(tf.maximum(C, 1e-9))
            i1 = C + 2.0 / lam                                # I1 = C + 2/sqrt(C)
            i2 = 2.0 * lam + 1.0 / C                          # I2 = 2 sqrt(C)+1/C
            # normalized so that reference (C=1 -> I=3) maps to 0, scale ~ s_C
            return tf.concat([(i1 - 3.0) / self.s_C, (i2 - 3.0) / self.s_C],
                             axis=-1)
        raise ValueError(self.energy_inputs)

    def _temp_features(self, x):
        """Temperature representation (H2). Returns list of [B,T,1] tensors."""
        if not self.use_temperature:
            return []
        theta_til = x[..., 4:5]
        feats = []
        if self.temp_rep in ("normalized", "both"):
            feats.append(theta_til)
        if self.temp_rep in ("inv_kelvin", "both"):
            theta_phys = self.m_theta + self.s_theta * theta_til
            inv_t = 1.0 / (theta_phys + 273.15)       # Arrhenius argument 1/T[K]
            lo = 1.0 / (self.m_theta + self.s_theta + 273.15)
            hi = 1.0 / (self.m_theta - self.s_theta + 273.15)
            mid, half = (hi + lo) / 2.0, max((hi - lo) / 2.0, 1e-12)
            feats.append((inv_t - mid) / half)
        return feats

    def _env_features(self, x):
        """Conditioning features: vnp, w (+ temperature representation)."""
        return tf.concat([x[..., 2:3], x[..., 3:4]] + self._temp_features(x),
                         axis=-1)

    def call(self, inputs, training=False):
        x = inputs["x"]                              # [B,T,5] normalized
        lam = inputs["lam"]                          # [B,T,1] physical stretch
        env = self._env_features(x)                  # [B,T,2(+temp)]
        dt_phys = self.m_dt + self.s_dt * x[..., 1:2]

        if self.drop_dt_feature:
            enc_feats = tf.concat([x[..., 0:1], env], axis=-1)
        else:
            enc_feats = tf.concat([x[..., 0:1], x[..., 1:2], env], axis=-1)
        init_state = None
        if self.learned_z0:
            env0 = env[:, 0, :]
            init_state = [net(env0) for net in self.z0_net]
        h = enc_feats
        for i, cell in enumerate(self.encoder):
            if self.rnn_kind == "expint":
                h = tf.concat([h, dt_phys], axis=-1)  # dt must be last column
            h = cell(h, training=training,
                     initial_state=init_state if i == 0 else None)
        zt = h
        for layer in self.z_net:
            zt = layer(zt)
        z = self.z_out(zt)                           # [B,T,nz]
        if self.z_l2 > 0:
            self.add_loss(self.z_l2 * tf.reduce_mean(tf.square(z)))

        Ctil = x[..., 0:1]

        Ctil_psi = tf.identity(Ctil)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(Ctil_psi)
            tape.watch(z)
            cond = tf.concat([z, env], axis=-1) if self.condition_energy else z
            y = self._energy_y(Ctil_psi)
            y_ref = self._energy_y(tf.fill(tf.shape(Ctil_psi), self.Ctil_ref))
            psi_raw = self.energy([y, cond])
            psi_ref = self.energy([y_ref, cond])
            psi_hat = psi_raw - psi_ref              # psi_hat(C=I, .) == 0
        dpsi_dCtil = tape.gradient(psi_hat, Ctil_psi)
        tau = tape.gradient(psi_hat, z)              # dpsi_hat/dz  [B,T,nz]
        del tape
        if dpsi_dCtil is None:                       # energy independent of C
            dpsi_dCtil = tf.zeros_like(Ctil_psi)
        if tau is None:                              # energy independent of z
            tau = tf.zeros_like(z)

        S = 2.0 * (self.s_psi / self.s_C) * dpsi_dCtil          # PK2 [MPa]
        if self.stress_measure == "cauchy":
            sigma = S * lam ** 2
        elif self.stress_measure == "pk1":
            sigma = S * lam
        else:
            sigma = S

        dz = z[:, 1:, :] - z[:, :-1, :]
        zdot = dz / tf.maximum(dt_phys[:, 1:, :], 1e-8)
        D = -self.s_psi * tf.reduce_sum(tau[:, 1:, :] * zdot,
                                        axis=-1, keepdims=True)  # [B,T-1,1] MPa/s

        return {"sigma": sigma, "S": S, "psi": self.s_psi * psi_hat,
                "psi_hat": psi_hat, "D": D, "z": z, "tau": tau}
