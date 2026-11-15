import numpy as np
import pytest

from maat.pythia import _shard_path, date_rows


def test_date_rows_reports_corrected_mi_and_null():
    rng = np.random.default_rng(0)
    ck = np.arange(1000, 21000, 1000)
    exposure = rng.integers(1000, 20000, size=600)
    M = 3.0 + rng.normal(0, 0.01, (600, len(ck)))
    out = date_rows(ck, M, exposure)
    assert out["acc"] <= out["acc_null_p95"] + 0.02
    assert abs(out["mi_coarse"]) < 0.1 and out["mi_raw"] > out["mi_corrected"]
    M2 = M + np.where(ck[None] > exposure[:, None], -0.5, 0.0)
    hit = date_rows(ck, M2, exposure)
    assert hit["acc"] > 0.9 > hit["acc_null_p95"] and hit["mi_coarse_frac"] > 0.8


def test_shard_path_bounds():
    assert _shard_path("r", 20).endswith("document-00020-of-00020.bin")
    with pytest.raises(IndexError):
        _shard_path("r", 21)
