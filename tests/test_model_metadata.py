"""Release-artifact metadata: per-model files, hashes, manifest, and the
guarantee that production inference never touches the archived legacy code."""

import hashlib
import json
import os

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REL = os.path.join(REPO, "artifacts", "release")
pytestmark = pytest.mark.skipif(not os.path.isdir(REL),
                                reason="release artifacts not packaged")

MODELS = ["paper_faithful", "optimized_expint", "strict_gsm"]


def test_release_layout_complete():
    for name in MODELS:
        d = os.path.join(REL, name)
        for fn in ("weights_best.h5", "feature_scaler.json",
                   "target_scale.json", "config_resolved.json",
                   "model_metadata.json", "reference_metrics.json",
                   "artifact_hashes.json"):
            assert os.path.exists(os.path.join(d, fn)), f"{name}/{fn}"
    assert os.path.exists(os.path.join(REL, "manifest.json"))
    assert os.path.exists(os.path.join(REL, "README.md"))


def test_hashes_match_files():
    for name in MODELS:
        d = os.path.join(REL, name)
        with open(os.path.join(d, "artifact_hashes.json")) as f:
            hashes = json.load(f)
        for fn, expected in hashes.items():
            h = hashlib.sha256()
            with open(os.path.join(d, fn), "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 16), b""):
                    h.update(chunk)
            assert h.hexdigest() == expected, f"hash mismatch: {name}/{fn}"


def test_manifest_contents():
    with open(os.path.join(REL, "manifest.json")) as f:
        m = json.load(f)
    assert m["schema_version"] == 1
    assert m["default_model"] == "optimized_expint"
    assert set(m["models"]) == set(MODELS)
    assert len(m["git_commit"]) == 40
    for name in MODELS:
        e = m["models"][name]
        assert e["reference_MAE_MPa"] > 0
        assert "sha256" in e and "validated_domain" in e
    assert "reproducibility" in m and "smoke_test" in m["reproducibility"]


def test_metadata_consistent_with_registry():
    import sys
    sys.path.insert(0, os.path.join(REPO, "src"))
    from pidl.model_registry import get_model_info

    for name in MODELS:
        with open(os.path.join(REL, name, "model_metadata.json")) as f:
            meta = json.load(f)
        info = get_model_info(name)
        assert meta["name"] == name
        assert meta["reference_metrics"] == info.reference_metrics


def test_legacy_code_not_used_by_production_inference():
    """Archived legacy modules must not be imported by the production API."""
    import subprocess
    import sys

    code = (
        "import sys, os; sys.path.insert(0, os.path.join(%r, 'src'));"
        "from pidl.inference import ConstitutiveSurrogate;"
        "s = ConstitutiveSurrogate.from_pretrained('optimized_expint');"
        "import numpy as np;"
        "s.rollout(np.linspace(0, .01, 10)[None,:], .5,"
        " [{'vnp':5.,'w':0.,'theta':23.}]);"
        "bad = [m for m in sys.modules if m in"
        " ('DL_model', 'Main_ML', 'misc')];"
        "assert not bad, f'legacy modules imported: {bad}';"
        "print('LEGACY_ISOLATED')" % REPO)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, cwd=REPO, timeout=600)
    assert r.returncode == 0, r.stderr
    assert "LEGACY_ISOLATED" in r.stdout


def test_legacy_files_untouched():
    """The archived scripts (legacy/ folder, or repo root on the dev
    branches) must be byte-identical to the published commit ffc9cd5."""
    import subprocess

    for fn in ("Main_ML.py", "DL_model.py", "misc.py"):
        orig = subprocess.run(["git", "show", f"ffc9cd5:{fn}"],
                              capture_output=True, cwd=REPO)
        assert orig.returncode == 0, f"original blob missing for {fn}"
        for cand in (os.path.join(REPO, "legacy", fn),
                     os.path.join(REPO, fn)):
            if os.path.exists(cand):
                with open(cand, "rb") as f:
                    got = f.read().replace(b"\r\n", b"\n")
                want = orig.stdout.replace(b"\r\n", b"\n")
                assert got == want, f"{fn} was modified!"
                break
        else:
            raise AssertionError(f"archived legacy file {fn} not found")
