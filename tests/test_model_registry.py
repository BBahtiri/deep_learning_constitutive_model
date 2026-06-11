"""Model registry: identifiers, default, metadata completeness, resolution."""

import os

import pytest

from pidl.model_registry import (DEFAULT_MODEL, get_model_info, list_models,
                                 resolve_model_artifact)

REQUIRED = ["paper_faithful", "optimized_expint", "strict_gsm"]


def test_canonical_models_registered():
    assert list_models() == REQUIRED


def test_default_is_optimized_expint():
    assert DEFAULT_MODEL == "optimized_expint"
    assert get_model_info(DEFAULT_MODEL).is_default
    # exactly one default
    assert sum(get_model_info(n).is_default for n in list_models()) == 1


def test_strict_gsm_is_optional_not_default():
    info = get_model_info("strict_gsm")
    assert info.is_optional and not info.is_default


def test_unknown_model_fails_clearly():
    with pytest.raises(KeyError, match="Unknown model name 'bogus'"):
        get_model_info("bogus")
    with pytest.raises(KeyError, match="Registered models"):
        resolve_model_artifact("legacy")


def test_all_models_resolve_to_existing_artifacts():
    for name in list_models():
        path = resolve_model_artifact(name)
        assert os.path.isdir(path), path
        for fn in ("weights_best.h5", "feature_scaler.json",
                   "target_scale.json", "config_resolved.json"):
            assert os.path.exists(os.path.join(path, fn)), f"{name}: {fn}"


def test_metadata_complete():
    keys = ("display_name", "architecture_family", "artifact", "config",
            "intended_use", "limitations", "stress_measure", "strain_measure",
            "units", "validated_domain", "timestep_guidance",
            "thermodynamic_guarantees", "reference_metrics")
    for name in list_models():
        d = get_model_info(name).to_dict()
        for k in keys:
            assert d[k], f"{name}: missing metadata field {k}"
        assert "val_MAE_MPa" in d["reference_metrics"]
        assert "stress_output" in d["units"]
        assert "temperature_C" in d["validated_domain"]
