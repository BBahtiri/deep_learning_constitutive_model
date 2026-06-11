"""Discretization-stable recurrent cells (hypothesis H5, Phase 5F).

ExpIntCell: exponential-integrator-inspired latent update. The hidden state
follows the exact solution of the linear relaxation ODE

    ds/dt = (g(x, s) - s) / tau(x, s)

over a step of physical length dt with g, tau frozen within the step:

    s_{t+1} = s_t + (1 - exp(-dt / tau)) * (g - s_t)

Properties:
  * dt enters structurally (not as a learned input feature): for slowly
    varying inputs the trajectory converges to the underlying ODE solution
    as dt -> 0, and sub-dividing a step approximately reproduces the same
    state - unlike LSTM/GRU, whose learned discrete map has no continuous-
    time limit (the measured weakness of B1 under re-discretization).
  * 0 < alpha = 1 - exp(-dt/tau) < 1 guarantees a stable convex update
    (no state explosion for any dt, any weights).
  * tau is bounded to [tau_min, tau_max] via a scaled sigmoid in log space;
    per-unit tau gives a learnable relaxation spectrum (multi-timescale
    memory, akin to a generalized-Maxwell spectrum).

The cell expects the LAST input column to be the physical dt in seconds;
remaining columns are ordinary features.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


class ExpIntCell(keras.layers.Layer):
    def __init__(self, units, hidden=None, tau_min=0.05, tau_max=5000.0,
                 l2=0.0, **kw):
        super().__init__(**kw)
        self.units = units
        self.hidden = hidden or units
        self.log_tau_min = float(np.log(tau_min))
        self.log_tau_max = float(np.log(tau_max))
        self.l2 = l2
        self.state_size = units
        self.output_size = units

    def build(self, input_shape):
        reg = keras.regularizers.l2(self.l2) if self.l2 else None
        self.pre = keras.layers.Dense(self.hidden, activation="swish",
                                      kernel_regularizer=reg, name="pre")
        self.g_head = keras.layers.Dense(self.units, activation="tanh",
                                         kernel_regularizer=reg, name="g")
        # bias init spreads initial relaxation times over the admissible range
        self.tau_head = keras.layers.Dense(
            self.units, kernel_regularizer=reg, name="log_tau",
            bias_initializer=keras.initializers.RandomUniform(-2.0, 2.0))
        super().build(input_shape)

    def call(self, inputs, states):
        s = states[0]
        x, dt = inputs[..., :-1], inputs[..., -1:]
        h = self.pre(tf.concat([x, s], axis=-1))
        g = self.g_head(h)
        # log-space bounded tau: sigmoid maps R -> (log_tau_min, log_tau_max)
        u = tf.sigmoid(self.tau_head(h))
        log_tau = self.log_tau_min + (self.log_tau_max - self.log_tau_min) * u
        tau = tf.exp(log_tau)
        alpha = 1.0 - tf.exp(-tf.maximum(dt, 0.0) / tau)
        s_new = s + alpha * (g - s)
        return s_new, [s_new]

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return [tf.zeros((batch_size, self.units), dtype=dtype or tf.float32)]
