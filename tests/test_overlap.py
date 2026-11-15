import numpy as np

from maat.overlap import MATCH_FLAG, unit_overlap


def rows(n, L, rng, lo=0):
    return np.concatenate([np.full((n, 1), 50256), lo + rng.integers(0, 40000, size=(n, L))], 1).astype(np.uint16)


def test_planted_duplicates_are_flagged():
    rng = np.random.default_rng(0)
    units, train = rows(6, 200, rng), rows(50, 200, rng)
    train[3, 20:120] = units[0, 1:101]
    units[2, 1:61] = units[1, 101:161]
    df = unit_overlap(units, train).set_index("unit_id")
    assert df.loc[0, "longest_match_tokens"] >= 100 and df.loc[0, "dup_flag"]
    assert df.loc[1, "longest_probe_match_tokens"] >= MATCH_FLAG and df.loc[1, "dup_flag"] and df.loc[2, "dup_flag"]
    assert not df.loc[[3, 4, 5], "dup_flag"].any() and (df.loc[[3, 4, 5], "train_overlap_frac"] == 0).all()


def test_short_match_not_flagged():
    rng = np.random.default_rng(1)
    units, train = rows(2, 200, rng), rows(10, 200, rng)
    train[0, 5:35] = units[0, 1:31]
    df = unit_overlap(units, train).set_index("unit_id")
    assert 13 <= df.loc[0, "longest_match_tokens"] < MATCH_FLAG and not df.loc[0, "dup_flag"]
