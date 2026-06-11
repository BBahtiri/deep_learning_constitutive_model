# Final dual-model release

Branch `dual-model-release` (from `mae-optimization` @ `6f58543`).
Machine-readable twin: `reports/final_dual_model_release.json`;
release artifacts + hashes: `artifacts/release/manifest.json`.

## 1–2. Included models and default

| id | role | default? |
|---|---|---|
| `paper_faithful` | repaired initial paper architecture (LSTM PIDL) | no |
| `optimized_expint` | accuracy/robustness-optimized ExpInt PIDL | **yes** |
| `strict_gsm` | hard-thermodynamics GSM | optional |

## 3–5. Direct answers

- **Repaired initial paper architecture:** `paper_faithful`
  (`artifacts/release/paper_faithful`). The published legacy scripts remain
  archived, untouched and unreachable from the production API (tested).
- **Lowest MAE:** `optimized_expint` — 3.14 ± 0.07 MPa (ensemble 2.81).
- **Guaranteed D ≥ 0:** `strict_gsm` (zero violations by construction).

## 6. Artifact paths

`artifacts/release/{paper_faithful, optimized_expint, strict_gsm}/`, each
with weights, scalers, resolved config, model_metadata.json,
reference_metrics.json, artifact_hashes.json (sha256), metrics.json,
split.json. Sources (untouched): `artifacts/M1_baseline_full`,
`artifacts/C3_expint_dtfree`, `artifacts/M2_gsm_full`.

## 7. Python usage

```python
from pidl.inference import ConstitutiveSurrogate

surrogate = ConstitutiveSurrogate.from_pretrained(model_name="optimized_expint")
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="paper_faithful")
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="strict_gsm")
# explicit path loading still works:
surrogate = ConstitutiveSurrogate.from_run("artifacts/C3_expint_dtfree")
# metadata: surrogate.model_name, .architecture_family, .units,
#           .validated_domain, .thermodynamic_guarantees, .reference_metrics
```

## 8. CLI usage

```bash
python scripts/predict.py --list-models
python scripts/predict.py --model optimized_expint \
    --input examples/example_history.csv --output predictions.csv
python scripts/predict.py --model paper_faithful \
    --input examples/example_history.csv --output predictions_paper_faithful.csv
```

## 9. Validation metrics (locked benchmark, condition-balanced MAE)

| model | MAE | worst cond. | R² | rediscretization 500/2000 | D<0 |
|---|---|---|---|---|---|
| paper_faithful | 5.73 | 20.8 | −0.12 | 13.8 / 12.1 | soft, ~1e-4 MPa/s |
| optimized_expint | **3.14 ± 0.07** | **6.46** | **0.85** | **3.09 / 3.03** | soft, ~1e-4 MPa/s |
| strict_gsm | 8.96 | 13.5 | −0.34 | 9.0 / 9.0 | **zero, exact** |

Artifact-level verification (`reports/dual_model_verification.md`): all
three artifacts load, are deterministic, reproduce their reference MAE to
<0.1 %, pass step-vs-rollout/reset/batch checks (5.7278 / 3.0445 / 8.9553
recomputed vs stored).

## 10. Validated operating domain (all models)

−20…60 °C; moisture 0 (dry) / 1 (saturated); v_np ∈ [0, 10] %
(interpolation only); log strain ≤ 0.072 (C ≤ 1.145); Δt 0.01–3 s tested;
uniaxial cyclic loading–unloading. Inputs: log strain [-], s, °C, %, 0/1;
outputs: Cauchy stress [MPa], ψ [MPa], D [MPa/s].

## 11. Known limitations

Single specimen per condition; unseen filler extrapolation fails (12.4 MPa
LOCO); 50 °C final cycles partly strain-extrapolative; `paper_faithful` is
timestep-sensitive; `optimized_expint`/`paper_faithful` enforce D ≥ 0
softly; `strict_gsm` is rollout-only and less accurate.

## 12–13. Tests and hashes

- 103 unit tests pass (70 prior + 33 release tests: registry, pretrained
  loading, dual-model inference, CLI, metadata/hashes, legacy isolation).
- Release smoke test: **PASSED** for all 3 models incl. sha256 validation
  (`reports/final_release_test_results.txt`).
- Hashes: `artifacts/release/manifest.json`,
  `reports/dual_model_artifact_manifest.json`.

## 14–15. Branch and commit

Branch `dual-model-release`; final commit: see
`reports/final_dual_model_release.json` (field `commit`) — the release
commit is the last on the branch containing this report.
