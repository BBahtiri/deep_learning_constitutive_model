# Release artifact manifest

Machine-readable source of truth: `artifacts/release/manifest.json`
(schema v1; includes release date, git commit, per-model sha256 hashes,
default model, environment requirements, validated domains, limitations and
reproducibility commands). Per-model hashes are also stored next to each
artifact in `artifact_hashes.json` and validated by
`scripts/run_release_smoke_test.py` and `tests/test_model_metadata.py`.

## Layout

```
artifacts/release/
  manifest.json                  release-wide metadata + hashes
  README.md                      quick usage
  paper_faithful/
  optimized_expint/              <- default
  strict_gsm/
    weights_best.h5              model weights (Keras H5, weights-only)
    feature_scaler.json          input scaler (train-only statistics)
    target_scale.json            multiplicative stress scale s_sigma
    config_resolved.json         exact resolved training configuration
    model_metadata.json          registry entry (units, domain, guarantees)
    reference_metrics.json       registry reference + stored evaluation
    artifact_hashes.json         sha256 of every file above
    metrics.json, split.json     full evaluation record + data split
```

The release folders are *copies* of the verified experiment artifacts
(retained on the development branches `mae-optimization` /
`dual-model-release`); provenance is recorded in
`manifest.json: models.<name>.source_artifact` and verified end-to-end in
`reports/dual_model_verification.md`.

## Integrity & reproduction

```bash
python scripts/run_release_smoke_test.py      # loads all models + checks hashes
```
(The packaging/verification tooling `package_release.py` /
`verify_release_artifacts.py` lives on the `dual-model-release` branch.)

Retraining commands for every model are embedded in
`manifest.json: reproducibility`.
