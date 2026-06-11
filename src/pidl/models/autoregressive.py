"""Configuration B - autoregressive challenger (black box, no thermodynamics).

A GRU/LSTM that receives the previous stress as an explicit input:

    sigma~_t = MLP( RNN([x~_t, sigma~_{t-1}]) )

Training uses teacher forcing (measured sigma_{t-1}); **evaluation is strictly
closed-loop**: the model feeds back its *own* prediction, so no ground-truth
future information leaks into the reported metrics
(tests/test_no_leakage.py::test_autoregressive_closed_loop).

This model provides NO thermodynamic guarantees (no free energy, no
dissipation, no guaranteed zero stress at zero strain). It exists purely as a
benchmark to quantify what the thermodynamic structure costs in raw accuracy.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


class AutoregressiveRNN(keras.Model):
    def __init__(self, *, rnn: str = "gru", rnn_units: int = 30,
                 rnn_layers: int = 2, head_hidden: int = 30,
                 s_sigma: float, l2: float = 0.0,
                 name: str = "autoregressive_rnn", **kw):
        super().__init__(name=name, **kw)
        self.s_sigma = float(s_sigma)
        cell_cls = keras.layers.GRUCell if rnn == "gru" else keras.layers.LSTMCell
        reg = keras.regularizers.l2(l2) if l2 else None
        self.cells = [cell_cls(rnn_units) for _ in range(rnn_layers)]
        self.stacked = keras.layers.StackedRNNCells(self.cells)
        self.rnn = keras.layers.RNN(self.stacked, return_sequences=True)
        self.head = keras.Sequential([
            keras.layers.Dense(head_hidden, activation="swish",
                               kernel_regularizer=reg),
            keras.layers.Dense(1, kernel_regularizer=reg),
        ])

    def call(self, inputs, training=False):
        """Teacher-forced pass (training). inputs['sigma_prev'] is the
        measured stress shifted by one step (sigma~_{t-1}, with 0 at t=0)."""
        x = inputs["x"]
        sp = inputs["sigma_prev"]
        feats = tf.concat([x, sp], axis=-1)
        h = self.rnn(feats, training=training)
        sig_til = self.head(h)
        return {"sigma": sig_til * self.s_sigma, "sigma_til": sig_til}

    def predict_closed_loop(self, inputs):
        """Inference: feed back own predictions (no ground truth)."""
        x = inputs["x"]
        B = tf.shape(x)[0]
        T = x.shape[1]
        state = self.stacked.get_initial_state(batch_size=B, dtype=x.dtype)
        sig_prev = tf.zeros((B, 1), dtype=x.dtype)
        outs = []
        for t in range(T):
            feat = tf.concat([x[:, t, :], sig_prev], axis=-1)
            h, state = self.stacked(feat, state)
            sig_prev = self.head(h)
            outs.append(sig_prev)
        sig_til = tf.stack(outs, axis=1)
        return {"sigma": sig_til * self.s_sigma, "sigma_til": sig_til}
