"""Analysis on a simulated fleet with a known planted trace: estimators must recover it."""

import json

import numpy as np
import pandas as pd
import pytest

from maat.analysis import (
    Fleet,
    aa_test,
    date_run,
    decay_fit,
    decay_summary,
    impulse_response,
    loro,
    membership,
    multi_exposure_recall,
    paired_effects,
    placebo_tests,
    pooled_mi,
    trace_by_age,
    with_jackknife,
)
from maat.config import ProbeConfig
from maat.schedule import build_schedule
from maat.telemetry import Store, read_table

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


def build_fleet(root, k_runs=K, strata=2, lags=(-16, -1, 0, 1, 2, 4, 8, 16, 32, 64, 128)):
    cfg = ProbeConfig(reps={1: 300, 3: 40}, n_canary=20, n_heldout=200, fleet_size=k_runs, strata=strata, focal_lags=lags, grid_every=10, panel_size=300, panel_every=5)
    s = build_schedule(cfg, STEPS, B, 10_000)
    s.save(root / "schedule")
    for k in range(k_runs):
        rd = root / f"r{k:02d}"
        rd.mkdir()
        optim = {"lr": 1e-3, "warmup_steps": 10, "schedule": "cosine", "min_lr_ratio": 0.1, "decay_frac": 0.2}
        stratum = s.stratum(k)
        conf = {"inclusion_row": k, "steps": STEPS, "optim": optim, "probe": {"focal_lags": list(lags)}, "model_seed": stratum, "data_seed": stratum}
        (rd / "config.json").write_text(json.dumps(conf))
        (rd / "summary.json").write_text(json.dumps({"status": "done", "step": STEPS}))
        st = Store(rd)
        bg = (np.arange(STEPS, dtype=np.uint64) * np.uint64(2654435761) + np.uint64(stratum)).astype(np.uint64)
        st.append("steps", pd.DataFrame({"step": np.arange(STEPS), "digest": bg + np.uint64(k), "bg_digest": bg}))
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


@pytest.fixture(scope="module")
def fleet(tmp_path_factory):
    return build_fleet(tmp_path_factory.mktemp("exp"))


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
    assert np.isfinite(fits["aic_obs"]).any() and (fits["delta_aic_obs"].dropna() >= 0).all() and (fits["delta_aic_obs"] == 0).sum() == fits["kind"].nunique()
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


def test_loro_with_two_runs_per_stratum_leaves_out_strata(fleet):
    j = loro(fleet)
    assert (j["jack_unit"] == "stratum").all() and (j["n_jack"] == 2).all()


def test_loro_with_three_runs_per_stratum_leaves_out_runs(tmp_path):
    f6 = build_fleet(tmp_path, k_runs=6, strata=2)
    j = loro(f6).set_index(["kind", "lag"])
    row = j.loc[("natural", 1)]
    assert row["jack_unit"] == "run" and row["n_jack"] == 6 and row["se_jack"] > 0
    assert row["effect"] == pytest.approx(-AMP, abs=0.02) and row["hi_jack"] < 0


@pytest.mark.parametrize("mode", ["ref", "ref_xseed"])
def test_reference_count_is_balanced(fleet, mode):
    for r in fleet.runs:
        others, use = fleet.ref_use(r, mode)
        n = use.sum(0)
        assert len(np.unique(n[n > 0])) == 1
        assert not (use & np.stack([fleet.inclusion[o.row] for o in others])).any()
        fl = fleet.units["group"].eq("fleet").to_numpy()
        member = fl & fleet.inclusion[r.row]
        assert (n[member] > 0).all() and (n[fleet.units["group"].eq("heldout").to_numpy()] > 0).all()


def test_membership_reports_auc_ci_and_p3_cohort(fleet):
    mem = membership(fleet)
    assert {"auc_lo", "auc_hi"} <= set(mem.columns)
    ok = mem[np.isfinite(mem["auc_lo"])]
    assert ((ok["auc_lo"] <= ok["auc"]) & (ok["auc"] <= ok["auc_hi"])).all()
    late = mem[(mem["age_bin"] == "last10pct") & (mem["kind"] == "natural") & (mem["reps"] == 1)]
    assert len(late) and (late["n_pos"] > 0).all()


def test_lr_eq_counts_learning_rate_after_the_exposure_update(fleet):
    curves, _ = decay_fit(fleet, n_boot=2)
    lr = fleet.lr_at(np.arange(fleet.steps + 1))
    c = curves[(curves["kind"] == "natural") & (curves["axis"] == "lr_eq")]
    assert c["x"].min() == pytest.approx(0.0, abs=1e-9)
    assert c["x"].max() <= (lr.sum() / lr.max()) + 1e-9


def test_analyze_gates_and_report(fleet, tmp_path):
    from maat.analysis import analyze
    from maat.report import write_report

    res = analyze(fleet.dir, strides=(1, 10))
    assert res["fleet_check"].empty
    pr = res["primary"].set_index("id")
    assert pr.loc["P0", "pass"] is None and "-256" in pr.loc["P0", "detail"]
    assert pr.loc["P1", "pass"] and pr.loc["P2", "pass"] and pr.loc["P2", "n_checks"] == K
    assert pr.loc["P0b/dating", "n_checks"] == K and pr.loc["P0b/membership", "n_checks"] == K
    assert pr.loc["P0b/dating", "pass"] and pr.loc["P0b/membership", "pass"]
    sec = res["secondary"]
    assert {"S3", "S4", "S9"} <= set(sec["id"]) and sec["p_holm"].notna().all() and (sec["p_holm"] >= sec["p"]).all()
    assert res["did_agreement"]["runs"].eq(K).all()
    md = write_report(res, tmp_path / "out", "sim").read_text()
    for section in ("## Primary endpoints", "## Secondary endpoints", "## Near-duplicate check", "### P2 per run", "### P3 per run"):
        assert section in md


def _copy(fleet, tmp_path):
    import shutil

    exp = tmp_path / "exp"
    shutil.copytree(fleet.dir, exp)
    return exp


def test_complete_fleet_validates(fleet):
    assert fleet.validate() == []


def test_missing_or_unfinished_run_is_refused(fleet, tmp_path):
    import shutil

    from maat.analysis import analyze

    exp = _copy(fleet, tmp_path)
    shutil.rmtree(exp / "r03")
    (exp / "r01" / "summary.json").write_text(json.dumps({"status": "interrupted", "step": 200}))
    probs = Fleet.load(exp).validate()
    assert any("3 run dirs" in p for p in probs) and any("rows [3]" in p for p in probs) and any("r01: status=interrupted" in p for p in probs)
    with pytest.raises(ValueError, match="fleet is not complete"):
        analyze(exp, strides=(1,))


def test_duplicate_row_and_seed_mismatch_are_detected(fleet, tmp_path):
    exp = _copy(fleet, tmp_path)
    c = json.loads((exp / "r01" / "config.json").read_text())
    (exp / "r01" / "config.json").write_text(json.dumps({**c, "inclusion_row": 0}))
    c = json.loads((exp / "r03" / "config.json").read_text())
    (exp / "r03" / "config.json").write_text(json.dumps({**c, "data_seed": 99}))
    probs = Fleet.load(exp).validate()
    assert any("inclusion_row used by several runs: [0]" in p for p in probs)
    assert any("stratum 1: runs disagree" in p for p in probs)


def test_background_digest_mismatch_is_detected(fleet, tmp_path):
    import shutil

    exp = _copy(fleet, tmp_path)
    t = read_table(exp / "r01", "steps")
    t.loc[t["step"] == 123, "bg_digest"] = np.uint64(7)
    shutil.rmtree(exp / "r01" / "tables" / "steps")
    st = Store(exp / "r01")
    st.append("steps", t)
    st.flush()
    probs = Fleet.load(exp).validate()
    assert probs == ["stratum 0: background digest of r01 differs from r00 at 1 steps (first 123)"]


def test_truncated_run_gives_clear_error(fleet, tmp_path):
    import shutil

    exp = _copy(fleet, tmp_path)
    for name in ("grid", "panel"):
        df = read_table(exp / "r01", name)
        shutil.rmtree(exp / "r01" / "tables" / name)
        st = Store(exp / "r01")
        st.append(name, df[df["step"] <= 200])
        st.flush()
    f = Fleet.load(exp)
    assert any("grid tables cover different steps" in p for p in f.validate())
    with pytest.raises(ValueError, match="r01: grid table has 21 evaluation steps"):
        paired_effects(f, "grid")
    with pytest.raises(ValueError, match="r01: panel table has"):
        date_run(f, f.runs[2], calibration="ref_xseed")


def _gate_inputs(f):
    from maat.analysis import placebo_margins

    focal = paired_effects(f, "focal", "nll")
    margins = placebo_margins(focal[focal["reps"] == 1])
    jack = loro(f)
    dating = pd.DataFrame([date_run(f, r, calibration="ref_xseed")[0] for r in f.runs])
    return {
        "impulse": impulse_response(f).assign(stat="nll"),
        "impulse_loro": jack,
        "placebo": with_jackknife(placebo_tests(f, "nll", margins), jack),
        "dating": dating,
        "membership": membership(f).assign(stat="nll"),
    }, margins


def test_p0_pass_and_fail_paths(tmp_path):
    from maat.analysis import primary_endpoints

    f = build_fleet(tmp_path, lags=(-256, -16, -1, 0, 1, 2, 4, 8, 16, 32, 64, 128))
    res, margins = _gate_inputs(f)
    pr = primary_endpoints(f, res).set_index("id")
    assert pr.loc["P0", "pass"] is True and pr.loc["P0", "n_checks"] == 4
    assert pr.loc["P1", "pass"] is True
    res["placebo"] = with_jackknife(placebo_tests(f, "nll", {"natural": 1e-6}), res["impulse_loro"])
    pr = primary_endpoints(f, res).set_index("id")
    assert pr.loc["P0", "pass"] is False and pr.loc["P0", "n_pass"] == 0
    res["fleet_check"] = pd.DataFrame({"problem": ["r03: no summary.json (run not finished)"]})
    pr = primary_endpoints(f, res)
    assert pr["pass"].isna().all() and pr["detail"].str.startswith("fleet incomplete").all()


def test_aa_membership_fails_closed(fleet):
    from maat.analysis import primary_endpoints

    res, _ = _gate_inputs(fleet)
    base = {"run": "r00", "score": "ref_xseed", "reps": 1, "auc": 0.5, "auc_lo": 0.4, "auc_hi": 0.6}
    for bad in (np.nan, 0.0):
        res["aa_membership"] = pd.DataFrame([{**base, "auc_p": 0.9}, {**base, "run": "r01", "auc_p": bad}])
        g = primary_endpoints(fleet, res).set_index("id").loc["P0b/membership"]
        assert g["pass"] is False and g["n_pass"] == 1


def test_perfect_aa_separation_gets_p_zero():
    from maat.stats import auc_delong

    assert auc_delong(np.array([5.0, 6, 7]), np.array([1.0, 2, 3])) == (1.0, 0.0)


def _truncate(rd, at):
    import shutil

    for name in ("grid", "panel", "focal", "steps"):
        df = read_table(rd, name)
        shutil.rmtree(rd / "tables" / name)
        st = Store(rd)
        st.append(name, df[df["step"] <= at])
        st.flush()
    (rd / "summary.json").write_text(json.dumps({"status": "interrupted", "step": at}))


def _break(exp, how):
    import shutil

    if how == "lone_run_in_stratum":
        shutil.rmtree(exp / "r03")
    elif how == "whole_stratum_missing":
        shutil.rmtree(exp / "r02")
        shutil.rmtree(exp / "r03")
    elif how == "died_before_tables":
        shutil.rmtree(exp / "r03" / "tables")
        (exp / "r03" / "summary.json").unlink()
    elif how == "died_mid_training":
        _truncate(exp / "r03", 200)
    elif how == "all_mid_training":
        for k in range(K):
            _truncate(exp / f"r{k:02d}", 200)


@pytest.mark.parametrize("how", ["lone_run_in_stratum", "whole_stratum_missing", "died_before_tables", "died_mid_training", "all_mid_training"])
def test_allow_incomplete_degrades_instead_of_crashing(fleet, tmp_path, how):
    from maat.analysis import analyze
    from maat.report import write_report

    exp = _copy(fleet, tmp_path)
    _break(exp, how)
    with pytest.raises(ValueError, match="fleet is not complete"):
        analyze(exp, strides=(1,))
    res = analyze(exp, strides=(1,), allow_incomplete=True)
    assert len(res["fleet_check"]) and res["primary"]["pass"].isna().all()
    assert "INCOMPLETE FLEET" in write_report(res, tmp_path / "out", how).read_text()
    used = set(res["dating"]["run"])
    if how in ("died_before_tables", "died_mid_training"):
        assert "r03" not in used and res["fleet_check"]["problem"].str.contains("r03 dropped").any()
    if how == "whole_stratum_missing":
        assert "ref_xseed" not in set(res["dating"]["calibration"])


def test_allow_incomplete_refuses_when_nothing_is_estimable(fleet, tmp_path):
    import shutil

    from maat.analysis import analyze

    exp = _copy(fleet, tmp_path)
    for k in (1, 2, 3):
        shutil.rmtree(exp / f"r{k:02d}")
    with pytest.raises(ValueError, match="no seed stratum has 2 usable runs"):
        analyze(exp, strides=(1,), allow_incomplete=True)


def test_membership_at_intermediate_checkpoint(fleet):
    mem = membership(fleet, step=200)
    assert (mem["step"] == 200).all()
    multi = mem[(mem["reps"] == 3) & (mem["age_bin"] == "all") & (mem["score"] == "loss")]
    assert len(multi) == K and (multi["n_pos"] > 0).all()
    assert not mem["age_bin"].isin(["nan", "None"]).any()


@pytest.mark.parametrize("row", [99, 2])
def test_allow_incomplete_drops_bad_inclusion_rows(fleet, tmp_path, row):
    from maat.analysis import analyze

    exp = _copy(fleet, tmp_path)
    c = json.loads((exp / "r03" / "config.json").read_text())
    (exp / "r03" / "config.json").write_text(json.dumps({**c, "inclusion_row": row}))
    probs = Fleet.load(exp).validate()
    assert any(("out of range: [99]" if row == 99 else "several runs: [2]") in p for p in probs)
    assert not any("two strata share" in p for p in probs)
    res = analyze(exp, strides=(1,), allow_incomplete=True)
    assert set(res["dating"]["run"]) == {"r00", "r01", "r02"} and res["primary"]["pass"].isna().all()
    assert res["fleet_check"]["problem"].str.contains("r03 dropped from the analysis: inclusion_row").any()


def test_table_missing_from_every_run_is_flagged(fleet, tmp_path):
    import shutil

    from maat.analysis import analyze

    exp = _copy(fleet, tmp_path)
    for k in range(K):
        shutil.rmtree(exp / f"r{k:02d}" / "tables" / "focal")
    assert Fleet.load(exp).validate() == [f"r{k:02d}: focal table is empty or missing" for k in range(K)]
    with pytest.raises(ValueError, match="fleet is not complete"):
        analyze(exp, strides=(1,))
    with pytest.raises(ValueError, match="no seed stratum has 2 usable runs"):
        analyze(exp, strides=(1,), allow_incomplete=True)


def test_runs_on_different_corpora_are_flagged(fleet, tmp_path):
    exp = _copy(fleet, tmp_path)
    for k in range(K):
        (exp / f"r{k:02d}" / "env.json").write_text(json.dumps({"corpus": {"file_hashes": {"probe.npy": "a" if k < 3 else "b"}}}))
    probs = Fleet.load(exp).validate()
    assert len(probs) == 1 and probs[0].startswith("runs trained on different corpora") and "r03" in probs[0]
