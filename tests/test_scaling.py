import numpy as np
import pytest

from pidl.scaling import FeatureScaler, TargetScale


def test_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.normal(3, 5, size=(7, 50, 4))
    sc = FeatureScaler().fit(x)
    xt = sc.transform(x)
    assert xt.min() >= -1 - 1e-12 and xt.max() <= 1 + 1e-12
    back = sc.inverse_transform(xt)
    np.testing.assert_allclose(back, x, rtol=0, atol=1e-10)


def test_eq27_convention():
    """transform must equal (x - (max+min)/2) / ((max-min)/2)  (paper Eq. 27)."""
    x = np.array([[2.0], [4.0], [10.0]])
    sc = FeatureScaler().fit(x)
    m, s = (10 + 2) / 2, (10 - 2) / 2
    np.testing.assert_allclose(sc.transform(x), (x - m) / s)


def test_constant_feature():
    x = np.ones((3, 10, 2))
    x[..., 1] = np.linspace(0, 1, 10)
    sc = FeatureScaler().fit(x)
    xt = sc.transform(x)
    assert np.all(xt[..., 0] == 0.0)               # constant -> 0
    np.testing.assert_allclose(sc.inverse_transform(xt), x, atol=1e-12)
    assert sc.constant_mask[0] and not sc.constant_mask[1]


def test_serialization_roundtrip(tmp_path):
    x = np.random.default_rng(1).normal(size=(4, 9, 3))
    sc = FeatureScaler().fit(x, feature_names=["a", "b", "c"])
    p = tmp_path / "scaler.json"
    sc.save(p)
    sc2 = FeatureScaler.load(p)
    np.testing.assert_allclose(sc2.transform(x), sc.transform(x), atol=0)
    assert sc2.feature_names == ["a", "b", "c"]
    assert sc.m_of("b") == sc2.m_of("b")


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        FeatureScaler().transform(np.zeros((2, 2)))


def test_target_scale_multiplicative():
    y = np.array([-2.0, 0.0, 8.0])
    ts = TargetScale().fit(y)
    assert ts.s == 8.0
    np.testing.assert_allclose(ts.transform(y), y / 8.0)
    # zero maps to zero: essential for the psi-sigma consistency
    assert ts.transform(np.zeros(3)).max() == 0.0
    np.testing.assert_allclose(ts.inverse_transform(ts.transform(y)), y)
