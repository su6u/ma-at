import numpy as np
import pytest

from maat.stats import auc, holm, mean_ci, mutual_information_bits, tpr_at_fpr


def test_auc_bounds():
    rng = np.random.default_rng(0)
    assert auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert abs(auc(rng.normal(size=4000), rng.normal(size=4000)) - 0.5) < 0.03


def test_tpr_at_fpr():
    pos, neg = np.arange(100, 200.0), np.arange(0, 1000.0)
    assert tpr_at_fpr(pos, neg, 0.001) == 0.0
    assert tpr_at_fpr(np.full(10, 2000.0), neg, 0.001) == 1.0
    assert np.isnan(tpr_at_fpr(pos, neg[:10], 0.001))


def test_mi():
    y = np.repeat(np.arange(8), 500)
    assert abs(mutual_information_bits(y, y) - 3.0) < 0.02
    rng = np.random.default_rng(0)
    assert abs(mutual_information_bits(y, rng.permutation(y))) < 0.02


def test_bootstrap_coverage():
    rng = np.random.default_rng(1)
    hits = 0
    for i in range(40):
        _, lo, hi = mean_ci(rng.normal(size=200), n=400, seed=i)
        hits += lo <= 0 <= hi
    assert hits >= 34


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


def test_equivalence_tost():
    from maat.stats import equivalence

    rng = np.random.default_rng(0)
    assert equivalence(rng.normal(0, 1, 4000), margin=0.1)["equivalent"]
    assert not equivalence(rng.normal(0.3, 1, 4000), margin=0.1)["equivalent"]
    assert not equivalence(rng.normal(0, 1, 20), margin=0.1)["equivalent"]


def test_mi_corrected_removes_small_sample_bias():
    from maat.analysis import mi_coarse, mi_corrected

    rng = np.random.default_rng(0)
    t = rng.integers(0, 2400, 154)
    noise = mi_corrected(rng.integers(0, 2400, 154), t)
    assert noise["mi_raw"] > 6 and abs(noise["mi_corrected"]) < 0.2
    assert mi_corrected(t, t)["mi_corrected"] < 0.2
    assert mi_coarse(t, t, 2400)["mi_coarse_frac"] > 0.8
    assert abs(mi_coarse(rng.integers(0, 2400, 154), t, 2400)["mi_coarse"]) < 0.2


def test_auc_ci_delong():
    from maat.stats import auc_ci

    rng = np.random.default_rng(0)
    a, lo, hi = auc_ci(rng.normal(0, 1, 400), rng.normal(0, 1, 400))
    assert lo < 0.5 < hi and lo < a < hi
    a, lo, hi = auc_ci(rng.normal(1, 1, 400), rng.normal(0, 1, 400))
    assert 0.5 < lo < a < hi
    boots = [auc_ci(*(rng.normal(m, 1, 200) for m in (0.5, 0)))[0] for _ in range(300)]
    _, lo, hi = auc_ci(rng.normal(0.5, 1, 200), rng.normal(0, 1, 200))
    assert (hi - lo) / 3.92 == pytest.approx(np.std(boots), rel=0.25)
