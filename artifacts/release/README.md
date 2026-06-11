# Release artifacts (2026-06-11, commit 69c9f56c)

Three selectable constitutive models. Load by canonical name:

```python
from pidl.inference import ConstitutiveSurrogate
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="optimized_expint")
```

| model | reference MAE | role |
|---|---|---|
| paper_faithful | 5.73 MPa | repaired initial paper architecture (LSTM PIDL) |
| optimized_expint | 3.14 +- 0.07 MPa | **default**: best accuracy, discretization-invariant |
| strict_gsm | 8.96 MPa | optional: D >= 0 by construction |

Each model folder contains: weights_best.h5, feature_scaler.json,
target_scale.json, config_resolved.json, model_metadata.json,
reference_metrics.json, artifact_hashes.json (sha256), metrics.json and
split.json. Integrity check + smoke test:

```bash
python scripts/run_release_smoke_test.py
```
