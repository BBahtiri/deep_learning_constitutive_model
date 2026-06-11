"""CLI (scripts/predict.py): listing, prediction with both primary models,
and the comparison example script."""

import os
import subprocess
import sys

import pandas as pd
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAS_ARTIFACTS = os.path.isdir(os.path.join(REPO, "artifacts", "release"))
HAS_EXAMPLE = os.path.exists(os.path.join(REPO, "examples",
                                          "example_history.csv"))
pytestmark = pytest.mark.skipif(not (HAS_ARTIFACTS and HAS_EXAMPLE),
                                reason="release artifacts/example missing")


def run_cli(*args):
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "scripts", "predict.py"), *args],
        capture_output=True, text=True, cwd=REPO, timeout=600)


def test_list_models():
    r = run_cli("--list-models")
    assert r.returncode == 0, r.stderr
    for name in ("paper_faithful", "optimized_expint", "strict_gsm"):
        assert name in r.stdout
    assert "Default recommendation: optimized_expint" in r.stdout
    assert "5.73" in r.stdout and "3.14" in r.stdout and "8.96" in r.stdout


@pytest.mark.parametrize("model", ["paper_faithful", "optimized_expint"])
def test_cli_prediction(model, tmp_path):
    out = tmp_path / f"pred_{model}.csv"
    r = run_cli("--model", model,
                "--input", os.path.join(REPO, "examples",
                                        "example_history.csv"),
                "--output", str(out))
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert list(df.columns) == ["time", "strain", "stress", "free_energy"]
    assert len(df) == 500 and df.stress.notna().all()
    assert df.stress.abs().max() < 500  # MPa sanity


def test_unknown_model_cli_error():
    r = run_cli("--model", "bogus", "--input",
                os.path.join(REPO, "examples", "example_history.csv"))
    assert r.returncode != 0
    assert "Unknown model name" in (r.stderr + r.stdout)


def test_comparison_example_runs():
    r = subprocess.run(
        [sys.executable, os.path.join(REPO, "examples",
                                      "compare_paper_and_optimized.py")],
        capture_output=True, text=True, cwd=REPO, timeout=900)
    assert r.returncode == 0, r.stderr
    res = pd.read_csv(os.path.join(REPO, "examples", "output",
                                   "comparison_predictions.csv"))
    assert list(res.columns) == ["time", "strain", "stress_paper_faithful",
                                 "stress_optimized_expint",
                                 "stress_difference"]
    assert os.path.exists(os.path.join(REPO, "examples", "output",
                                       "comparison_plot.png"))
