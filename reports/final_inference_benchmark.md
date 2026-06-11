# Inference runtime benchmark (CPU: Intel Core Ultra 7 258V, 8 threads)

`pidl.inference.ConstitutiveSurrogate.benchmark` (batch 10 × 1000 steps,
mean of repeats), plus the stateful-API equivalence checks from
`scripts/run_inference_smoke_test.py`.

| model | params | ckpt | s / 10-curve rollout | µs / step / curve | stateful vs rollout max diff |
|---|---|---|---|---|---|
| B1 (LSTM) | 16 993 | 232 kB | 0.93 | 93 | 2e-5 MPa |
| C2 (expint) | 22 282 | 273 kB | 3.06 | 306 | — |
| C3 (expint dt-free) | 22 242 | 273 kB | 5.56 | 556 | 3e-5 MPa |

Notes:
- All numbers are eager-mode TensorFlow CPU. The expint cell runs through
  `keras.layers.RNN`'s symbolic loop; a `tf.function`-compiled rollout
  (as used inside training) is ~5–10× faster and is the recommended
  integration path for FE coupling.
- One C3 step for a single material point costs ≈ 0.5 ms eager; a classical
  VEVP return-mapping iteration is of comparable order (paper Table 4
  reports near-parity for the original PIDL).
- Deterministic: repeated rollouts bit-identical; no label access at
  inference (Config A has no stress input by construction).
- Memory: < 300 kB weights + scaler JSONs; no GPU required.
