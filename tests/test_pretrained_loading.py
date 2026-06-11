"""from_pretrained loading of all release models + metadata exposure."""

import os

import numpy as np
import pytest

from pidl.inference import ConstitutiveSurrogate

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAS_ARTIFACTS = os.path.isdir(os.path.join(REPO, "artifacts", "release"))

pytestmark = pytest.mark.skipif(not HAS_ARTIFACTS,
                                reason="release artifacts not packaged")


def test_available_models():
    assert ConstitutiveSurrogate.available_models() == [
        "paper_faithful", "optimized_expint", "strict_gsm"]


@pytest.mark.parametrize("name", ["paper_faithful", "optimized_expint",
                                  "strict_gsm"])
def test_pretrained_loads_with_metadata(name):
    s = ConstitutiveSurrogate.from_pretrained(model_name=name)
    assert s.model_name == name
    assert s.architecture_family
    assert s.units["stress_output"].startswith("Cauchy")
    assert s.validated_domain["temperature_C"] == [-20.0, 60.0]
    assert s.thermodynamic_guarantees
    assert "val_MAE_MPa" in s.reference_metrics


def test_default_pretrained_is_optimized_expint():
    s = ConstitutiveSurrogate.from_pretrained()
    assert s.model_name == "optimized_expint"


def test_unknown_name_raises_no_fallback():
    with pytest.raises(KeyError, match="Unknown model name"):
        ConstitutiveSurrogate.from_pretrained(model_name="not_a_model")


def test_explicit_artifact_path_still_works():
    s = ConstitutiveSurrogate.from_run(
        os.path.join(REPO, "artifacts", "release", "optimized_expint"))
    out = s.rollout(np.linspace(0, 0.01, 20)[None, :], 0.5,
                    [{"vnp": 5.0, "w": 0.0, "theta": 23.0}])
    assert np.all(np.isfinite(out["sigma"]))


def test_model_info_classmethod():
    info = ConstitutiveSurrogate.model_info("paper_faithful")
    assert info.reference_metrics["val_MAE_MPa"] == 5.73
