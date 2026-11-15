import numpy as np
import pytest

from maat.data import EOT, Corpus
from maat.schedule import build_schedule
from maat.stream import BatchStream, unit_token_rows

STEPS, B, L = 60, 8, 16


def fake_corpus(n_probe=200, n_filler=200):
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 500, size=STEPS * B * L + L + 1, dtype=np.uint16)
    return Corpus(
        root=None,
        seq_len=L,
        background=bg,
        val=rng.integers(0, 500, size=10 * L + 1, dtype=np.uint16),
        probe=np.concatenate([np.full((n_probe, 1), EOT), 1000 + rng.integers(0, 500, size=(n_probe, L))], 1).astype(np.uint16),
        filler=np.concatenate([np.full((n_filler, 1), EOT), 2000 + rng.integers(0, 500, size=(n_filler, L))], 1).astype(np.uint16),
        meta={"vocab": 500},
    )


def test_schedule_invariants(tiny_probe):
    s = build_schedule(tiny_probe, STEPS, B, 200)
    ex, u = s.exposures, s.units
    assert not ex.duplicated(["step", "row"]).any()
    assert ex.groupby("unit_id").size().to_dict() == u.set_index("unit_id").loc[ex["unit_id"].unique(), "reps"].to_dict()
    held = u["group"].eq("heldout").to_numpy()
    assert not s.inclusion[:, held].any()
    assert (s.inclusion[:, ~held].sum(0) == tiny_probe.fleet_size // 2).all()
    fleet_part = u.loc[~held, "partner"].to_numpy()
    assert held[fleet_part].all()
    assert (u.loc[~held, "kind"].to_numpy() == u["kind"].to_numpy()[fleet_part]).all()
    assert s.fingerprint() == build_schedule(tiny_probe, STEPS, B, 200).fingerprint()
    for _, r in u[(~held) & u["reps"].eq(1)].iterrows():
        assert r["unit_id"] in s.focal[r["first_step"]]


def test_slot_capacity_and_panel(tiny_probe):
    from maat.config import replace

    cfg = replace(tiny_probe, max_probe_rows_per_step=1, panel_size=20, panel_every=7)
    s = build_schedule(cfg, STEPS * 2, B, 200)
    assert s.exposures.groupby("step").size().max() == 1
    assert s.exposures.groupby("unit_id")["step"].nunique().to_dict() == s.exposures.groupby("unit_id").size().to_dict()
    panel = s.units.iloc[s.panel]
    assert 15 <= len(panel) <= 20 and (panel["reps"] <= 1).all()
    assert {"fleet", "heldout"} <= set(panel["group"])
    assert s.panel_grid[0] == 0 and s.panel_grid[-1] == STEPS * 2 and np.all(np.diff(s.panel_grid) <= 7)
    with pytest.raises(ValueError):
        build_schedule(replace(tiny_probe, max_probe_rows_per_step=1), 30, B, 200)


def test_pool_too_small(tiny_probe):
    with pytest.raises(ValueError):
        build_schedule(tiny_probe, STEPS, B, 10)


def test_stream_pairing(tiny_probe):
    c = fake_corpus()
    s = build_schedule(tiny_probe, STEPS, B, len(c.probe))
    rows = unit_token_rows(c, s, 500, 0)
    a, b = BatchStream(c, s, rows, 0, 0), BatchStream(c, s, rows, 1, 0)
    for step in range(STEPS):
        ga, gb = a.global_batch(step)[0], b.global_batch(step)[0]
        slots = s.slots_at(step)
        free = np.setdiff1d(np.arange(B), slots["row"].to_numpy())
        assert (ga[free] == gb[free]).all()
        for _, sl in slots.iterrows():
            inc = s.inclusion[0, sl["unit_id"]]
            expect = rows[sl["unit_id"]] if inc else c.filler[sl["slot"]]
            assert (ga[sl["row"]] == expect).all()


def test_stream_ranks_partition_global(tiny_probe):
    c = fake_corpus()
    s = build_schedule(tiny_probe, STEPS, B, len(c.probe))
    rows = unit_token_rows(c, s, 500, 0)
    full = BatchStream(c, s, rows, 0, 0)
    ranks = [BatchStream(c, s, rows, 0, 0, rank=r, world=2) for r in range(2)]
    for step in (0, 7, STEPS - 1):
        g = full.get(step)
        parts = [r.get(step) for r in ranks]
        assert (np.concatenate([p.tokens.numpy() for p in parts]) == g.tokens.numpy()).all()
        assert sorted(np.concatenate([p.probe_unit_ids for p in parts]).tolist()) == sorted(g.probe_unit_ids.tolist())
        assert all(p.digest == g.digest for p in parts)


def test_background_single_epoch(tiny_probe):
    c = fake_corpus()
    s = build_schedule(tiny_probe, STEPS * 2, B, len(c.probe))
    with pytest.raises(ValueError):
        BatchStream(c, s, unit_token_rows(c, s, 500, 0), 0, 0)


def test_strata_balance(tiny_probe):
    from maat.config import replace

    s = build_schedule(replace(tiny_probe, fleet_size=8, strata=2), STEPS, B, 200)
    fleet = s.units["group"].eq("fleet").to_numpy()
    assert [s.stratum(k) for k in range(8)] == [0] * 4 + [1] * 4
    assert (s.inclusion[:4, fleet].sum(0) == 2).all() and (s.inclusion[4:, fleet].sum(0) == 2).all()
    assert s.fingerprint() != build_schedule(replace(tiny_probe, fleet_size=8, strata=1), STEPS, B, 200).fingerprint()
    with pytest.raises(ValueError):
        build_schedule(replace(tiny_probe, fleet_size=4, strata=4), STEPS, B, 200)


def test_negative_focal_lags(tiny_probe):
    from maat.config import replace

    s = build_schedule(replace(tiny_probe, focal_lags=(-4, -1, 0, 1)), STEPS, B, 200)
    u = s.units[(s.units["group"] == "fleet") & (s.units["reps"] == 1)]
    for uid, t in zip(u["unit_id"], u["first_step"], strict=True):
        for lag in (-4, -1, 0, 1):
            if 0 <= t + lag <= STEPS:
                assert uid in s.focal[t + lag]
    assert min(s.focal) >= 0


def test_data_seed_changes_order_not_content(tiny_probe):
    c = fake_corpus()
    s = build_schedule(tiny_probe, STEPS, B, len(c.probe))
    rows = unit_token_rows(c, s, 500, 0)
    a, b = BatchStream(c, s, rows, 0, data_seed=0), BatchStream(c, s, rows, 0, data_seed=1)
    assert sorted(a.perm.tolist()) == sorted(b.perm.tolist()) and (a.perm != b.perm).any()


def test_background_digest_matches_within_stratum(tiny_probe):
    c = fake_corpus()
    s = build_schedule(tiny_probe, STEPS, B, len(c.probe))
    rows = unit_token_rows(c, s, 500, 0)
    a, b = BatchStream(c, s, rows, 0, 0), BatchStream(c, s, rows, 1, 0)
    full_differs = 0
    for step in range(STEPS):
        ba, bb = a.get(step), b.get(step)
        assert ba.bg_digest == bb.bg_digest
        full_differs += ba.digest != bb.digest
    assert full_differs > 0
    assert BatchStream(c, s, rows, 0, 1).get(0).bg_digest != a.get(0).bg_digest


def test_fingerprint_covers_focal_plan_and_grid(tiny_probe):
    from maat.config import replace

    base = build_schedule(tiny_probe, STEPS, B, 200).fingerprint()
    assert build_schedule(replace(tiny_probe, focal_lags=(-1, 0, 1, 2, 4, 8)), STEPS, B, 200).fingerprint() != base
    assert build_schedule(replace(tiny_probe, grid_every=7), STEPS, B, 200).fingerprint() != base
    assert build_schedule(tiny_probe, STEPS, B, 200).fingerprint() == base
