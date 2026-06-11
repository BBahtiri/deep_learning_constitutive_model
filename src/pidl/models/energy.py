"""Free-energy networks.

PICNN (partially input-convex neural network, Amos et al. 2017; used by the
paper Eqs. 28-29): the output is convex in the "convex inputs" y (strain
measure / invariants) and arbitrary (non-convex) in the conditioning inputs
x (internal variables z and environmental conditions).

Convexity in y holds because
  * all weights acting on the convex path (wz below) are constrained >= 0,
  * the gates multiplying the convex-path state are made non-negative (relu),
  * activations on the convex path (softplus) are convex and non-decreasing,
  * y enters every layer only through terms affine in y.

The raw output psi_raw is unconstrained in sign; the model anchors it via
psi_hat(y, x) = psi_raw(y, x) - psi_raw(y_ref, x), which preserves convexity
in y (subtraction of a y-constant) and enforces psi_hat(y_ref, .) == 0
identically (paper: psi(C=I) = 0). Verified in tests/test_stress_derivation.py.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


class NonNegDense(keras.layers.Dense):
    """Dense layer with weights constrained to be non-negative."""

    def __init__(self, units, **kw):
        kw.setdefault("kernel_constraint", keras.constraints.NonNeg())
        super().__init__(units, **kw)


class PICNNEnergy(keras.layers.Layer):
    """psi_raw(y; x): convex in y, arbitrary in x.

    Layer recursion (standard PICNN, Amos et al. 2017 Eq. 3):
        u_{i+1} = swish(W_u u_i + b_u)                          (conditioning)
        c_{i+1} = softplus( wz_i[ c_i * relu(wzu_i u_i) ]       (wz_i >= 0)
                          + wy_i[ y * (wyu_i u_i) ]
                          + wu_i u_i + b_i )
    Output: NonNeg linear on c_L (keeps convexity in y) + linear in u_L.
    """

    def __init__(self, hidden: int = 30, depth: int = 2, name="picnn_energy",
                 l2: float = 0.0, **kw):
        super().__init__(name=name, **kw)
        self.hidden = hidden
        self.depth = depth
        self.l2 = l2

    def build(self, input_shape):
        y_shape, _ = input_shape
        ydim = int(y_shape[-1])
        reg = keras.regularizers.l2(self.l2) if self.l2 else None
        self.u_layers, self.wz, self.wzu, self.wy, self.wyu, self.wu = \
            [], [], [], [], [], []
        for i in range(self.depth):
            # the u-path feeds the *next* layer's gates; the last update
            # would be dead weights, so it is skipped
            self.u_layers.append(keras.layers.Dense(
                self.hidden, activation="swish", kernel_regularizer=reg,
                name=f"u{i}") if i < self.depth - 1 else None)
            if i > 0:
                self.wz.append(NonNegDense(self.hidden, use_bias=False,
                                           kernel_regularizer=reg, name=f"wz{i}"))
                self.wzu.append(keras.layers.Dense(self.hidden, name=f"wzu{i}"))
            else:
                self.wz.append(None)
                self.wzu.append(None)
            self.wy.append(keras.layers.Dense(self.hidden, use_bias=False,
                                              kernel_regularizer=reg,
                                              name=f"wy{i}"))
            self.wyu.append(keras.layers.Dense(ydim, name=f"wyu{i}"))
            self.wu.append(keras.layers.Dense(self.hidden,
                                              kernel_regularizer=reg,
                                              name=f"wu{i}"))
        # NOTE: no additive x-only output term (out_u of the canonical PICNN):
        # it would cancel exactly in the anchored energy psi_raw(y,x) -
        # psi_raw(y_ref,x) and therefore receives no gradient (dead weights).
        self.out_c = NonNegDense(1, use_bias=False, kernel_regularizer=reg,
                                 name="out_c")
        super().build(input_shape)

    def call(self, inputs):
        y, x = inputs  # y: [..., ydim] convex path; x: [..., xdim] conditioning
        u = x
        c = None
        for i in range(self.depth):
            terms = self.wy[i](y * self.wyu[i](u)) + self.wu[i](u)
            if c is not None:
                terms = terms + self.wz[i](c * tf.nn.relu(self.wzu[i](u)))
            c = tf.nn.softplus(terms)
            if self.u_layers[i] is not None:
                u = self.u_layers[i](u)
        return self.out_c(c)


class MLPEnergy(keras.layers.Layer):
    """Unconstrained MLP energy (legacy-style ablation: no convexity)."""

    def __init__(self, hidden: int = 30, depth: int = 2, l2: float = 0.0,
                 name="mlp_energy", **kw):
        super().__init__(name=name, **kw)
        reg = keras.regularizers.l2(l2) if l2 else None
        self.h = [keras.layers.Dense(hidden, activation="softplus",
                                     kernel_regularizer=reg) for _ in range(depth)]
        self.out = keras.layers.Dense(1, kernel_regularizer=reg)

    def call(self, inputs):
        y, x = inputs
        t = tf.concat([y, x], axis=-1)
        for layer in self.h:
            t = layer(t)
        return self.out(t)


def make_energy(kind: str, hidden: int, depth: int, l2: float = 0.0,
                name: str = "energy"):
    if kind == "picnn":
        return PICNNEnergy(hidden=hidden, depth=depth, l2=l2, name=name)
    if kind == "mlp":
        return MLPEnergy(hidden=hidden, depth=depth, l2=l2, name=name)
    raise ValueError(f"Unknown energy kind: {kind}")
