"""Analysis on a simulated fleet with a known planted trace: estimators must recover it."""

import json

import numpy as np
import pandas as pd
import pytest

from maat.analysis import Fleet, aa_test, date_run, decay_fit, decay_summary, impulse_response, loro, membership, multi_exposure_recall, placebo_tests, pooled_mi, trace_by_age, with_jackknife
from maat.config import ProbeConfig
from maat.schedule import build_schedule
from maat.telemetry import Store

STEPS, B, K = 400, 8, 4
AMP, TAU = 0.3, 40.0


def loss(units, include, steps, rng, stratum=0):
    first, reps = units["first_step"].to_numpy(), units["reps"].to_numpy()
    base = np.random.default_rng(123).normal(3.0, 0.5, len(units)) + np.random.default_rng(stratum + 7).normal(0, 0.02, len(units))
    drift = 2.0 * np.exp(-np.asarray(steps) / 100.0)
    L = base[:, None] + drift[None] + rng.normal(0, 0.01, (len(units), len(steps)))
    age = np.asarray(steps)[None] - 1 - first[:, None]
    hit = include[:, None] & (reps[:, None] >= 1) & (age >= 0)
    return L - np.where(hit, AMP * np.exp(-np.clip(age, 0, None) / TAU), 0.0)


@pytest.fixture(scope="module")
def fleet(tmp_path_factory):
    root = tmp_path_factory.mktemp("exp")
    lags = (-16, -1, 0, 1, 2, 4, 8, 16, 32, 64, 128)
    cfg = ProbeConfig(reps={1: 300, 3: 40}, n_canary=20, n_heldout=200, fleet_size=K, strata=2, focal_lags=lags, grid_every=10, panel_size=300, panel_every=5)
    s = build_schedule(cfg, STEPS, B, 10_000)
    s.save(root / "schedule")
    for k in range(K):
        rd = root / f"r{k:02d}"
        rd.mkdir()
        optim = {"lr": 1e-3, "warmup_steps": 10, "schedule": "cosine", "min_lr_ratio": 0.1, "decay_frac": 0.2}
        (rd / "config.json").write_text(json.dumps({"inclusion_row": k, "steps": STEPS, "optim": optim, "probe": {"focal_lags": list(lags)}}))
        stratum = s.stratum(k)
        st = Store(rd)
        rng = np.random.default_rng(k)
        inc = s.inclusion[k]
        G = loss(s.units, inc, s.grid, rng, stratum)
        uid = np.repeat(s.units["unit_id"].to_numpy(), len(s.grid))
        df = pd.DataFrame({"step": np.tile(s.grid, len(s.units)), "unit_id": uid, "nll": G.ravel()})
        for c in ("mink", "minkpp", "ent"):
            df[c] = df["nll"]
        st.append("grid", df)
        pm = s.units["panel"].to_numpy()
        P = loss(s.units[pm].reset_index(drop=True), inc[pm], s.panel_grid, rng, stratum)
        pid = np.repeat(np.flatnonzero(pm), len(s.panel_grid))
        pdf = pd.DataFrame({"step": np.tile(s.panel_grid, int(pm.sum())), "unit_id": pid, "nll": P.ravel()})
        for c in ("mink", "minkpp", "ent"):
            pdf[c] = pdf["nll"]
        st.append("panel", pdf)
        rows = []
        for step, ids in s.focal.items():
            v = loss(s.units.iloc[ids].reset_index(drop=True), inc[ids], [step], rng, stratum)[:, 0]
            rows.append(pd.DataFrame({"step": step, "unit_id": ids, "nll": v, "mink": v, "minkpp": v, "ent": v}))
        st.append("focal", pd.concat(rows))
        st.flush()
    return Fleet.load(root)


def test_impulse_recovers_planted_trace(fleet):
    ir = impulse_response(fleet)
    nat = ir[ir["kind"] == "natural"].set_index("lag")
    assert abs(nat.loc[0, "effect"]) < 0.01
    assert nat.loc[1, "effect"] == pytest.approx(-AMP, abs=0.02)
    assert nat.loc[32, "effect"] == pytest.approx(-AMP * np.exp(-31 / TAU), abs=0.02)
    d = decay_summary(ir).set_index("kind").loc["natural"]
    assert d["half_life_steps"] == pytest.approx(TAU * np.log(2), rel=0.25)


def test_placebos_and_strata(fleet):
    assert fleet.strata == 2 and [fleet.stratum(r) for r in fleet.runs] == [0, 0, 1, 1]
    pl = placebo_tests(fleet)
    nat = pl[pl["kind"] == "natural"]
    assert set(nat["lag"]) == {-16, -1, 0} and nat["equivalent"].all()
    by = impulse_response(fleet, by=("stratum",), per_stratum=True)
    lag1 = by[(by["kind"] == "natural") & (by["lag"] == 1)]
    assert len(lag1) == 2 and np.allclose(lag1["effect"], -AMP, atol=0.03)


def test_aa_pipeline_is_null(fleet):
    margins = {"natural": 0.1 * AMP, "canary": 0.1 * AMP}
    aa = aa_test(fleet, margins)
    nat = aa["aa_impulse"][aa["aa_impulse"]["kind"] == "natural"]
    assert len(nat) and nat["equivalent"].all()
    d = aa["aa_dating"]
    assert (d["changepoint/acc"] <= d["changepoint/acc_null_p95"] + 0.05).all()
    assert d["changepoint/mi_corrected"].abs().max() < 0.5 and d["changepoint/mi_coarse"].abs().max() < 0.3
    assert abs(aa["aa_membership"].groupby("score")["auc"].mean() - 0.5).max() < 0.15


def test_dating_beats_chance(fleet):
    for cal in ("pop", "ref", "ref_xseed"):
        m, preds = date_run(fleet, fleet.runs[0], calibration=cal)
        assert m["table"] == "panel" and m["interval"] == 5
        assert m["n_members"] == int((fleet.units["panel"] & fleet.mask("natural", 1) & fleet.inclusion[0]).sum())
        assert m["changepoint/acc"] > 0.9
        assert m["matched/acc"] > 0.9
        assert m["changepoint/acc_null_p95"] < 0.1
        assert m["matched/detect_auc"] > 0.95
        assert m["changepoint/mi_corrected"] > 0.5 and m["changepoint/mi_coarse_frac"] > 0.6
        preds.assign(calibration=cal)
    pooled = pooled_mi(preds.assign(calibration="ref"))
    assert (pooled["mi_corrected"] > 0.5).all() and (pooled["mi_coarse_frac"] > 0.6).all() and (pooled["mi_null_mean"] > 0).all()
    coarse, _ = date_run(fleet, fleet.runs[0], calibration="ref", stride=10)
    assert coarse["interval"] == 50 and coarse["changepoint/acc"] > 0.8


def test_membership_and_recency(fleet):
    mem = membership(fleet)
    allbins = mem[(mem["age_bin"] == "all") & (mem["kind"] == "natural") & (mem["reps"] == 1)]
    assert allbins.groupby("score")["auc"].mean()["ref"] > allbins.groupby("score")["auc"].mean()["loss"]
    tba = trace_by_age(fleet)
    nat = tba[(tba["kind"] == "natural") & (tba["reps"] == 1)]
    assert nat["effect"].iloc[0] < nat["effect"].iloc[-1]


def test_multi_exposure(fleet):
    r = multi_exposure_recall(fleet, fleet.runs[0])
    assert (r["recall"] > 5 * r["chance"]).all()


def test_leave_one_run_out(fleet):
    j = loro(fleet).set_index(["kind", "lag"])
    row = j.loc[("natural", 1)]
    assert row["n_runs"] == K and row["se_jack"] > 0 and row["lo_jack"] < -AMP < row["hi_jack"]
    pl = with_jackknife(placebo_tests(fleet), loro(fleet))
    assert pl.loc[pl["kind"] == "natural", "equivalent_both"].all()


def test_decay_fit_recovers_time_constant(fleet):
    curves, fits = decay_fit(fleet, n_boot=30)
    assert set(curves["axis"]) == {"steps", "lr_eq"}
    f = fits[(fits["kind"] == "natural") & (fits["axis"] == "steps")].set_index("model")
    ex = f.loc["exp_plateau"]
    assert ex["half_life"] == pytest.approx(TAU * np.log(2), rel=0.25)
    assert ex["half_life_lo"] <= ex["half_life"] <= ex["half_life_hi"]
    assert abs(ex["c"]) < 0.02 and ex["delta_aic"] < 10
    assert (curves["cohort_units"] > 0).all()


def test_flagged_units_are_excluded(fleet, tmp_path):
    import shutil

    exp = tmp_path / "exp"
    shutil.copytree(fleet.dir, exp)
    u = fleet.units
    flag = np.zeros(len(u), bool)
    flag[np.flatnonzero(fleet.mask("natural", 1))[:25]] = True
    pd.DataFrame({"unit_id": u["unit_id"], "train_overlap_frac": 0.0, "longest_match_tokens": 0, "probe_overlap_frac": 0.0, "dup_flag": flag}).to_parquet(exp / "schedule" / "overlap.parquet")
    strict, loose = Fleet.load(exp), Fleet.load(exp, include_flagged=True)
    assert (strict.units["group"] == "flagged").sum() == 25 and not (loose.units["group"] == "flagged").any()
    assert strict.mask("natural", 1).sum() == loose.mask("natural", 1).sum() - 25
