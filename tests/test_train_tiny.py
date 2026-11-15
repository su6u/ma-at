"""End-to-end training on CPU with tiny models."""

import dataclasses
import json
import shutil

import pytest

from maat.config import ModelConfig, OptimConfig, ProbeConfig, RunConfig, TelemetryConfig
from maat.data import prepare_synthetic
from maat.telemetry import read_table, read_tokens


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    meta = prepare_synthetic(str(d), seq_len=16, vocab=64, n_docs=1500)
    assert set(meta["file_hashes"]) == {"background.bin", "val.bin", "probe.npy", "filler.npy"}
    assert prepare_synthetic(str(tmp_path_factory.mktemp("again")), seq_len=16, vocab=64, n_docs=1500)["file_hashes"] == meta["file_hashes"]
    return str(d)


def cfg(data_dir, out_root, **kw):
    return RunConfig(
        experiment="tiny",
        model=ModelConfig(vocab_size=50304, d_model=16, n_layers=1, n_heads=2, seq_len=16, ffn_dim=32),
        optim=OptimConfig(lr=1e-2, warmup_steps=3),
        probe=ProbeConfig(reps={1: 16, 2: 2}, n_canary=4, n_heldout=8, fleet_size=2, focal_lags=(0, 1, 2, 4), grid_every=6, panel_size=12, panel_every=2),
        telemetry=TelemetryConfig(log_every=5, diag_every=6, ckpt_every=12, snapshot_every=12, fingerprint_every=6, flush_every=6, wandb_mode="disabled", upload_artifact=False),
        steps=24,
        batch_rows=8,
        micro_rows=4,
        eval_rows=8,
        val_every=12,
        val_rows=4,
        compile=False,
        eval_dtype="float32",
        data_dir=data_dir,
        out_root=out_root,
        **kw,
    )


def fingerprints(run_dir):
    return {e["step"]: e["params"] for e in map(json.loads, (run_dir / "events.jsonl").read_text().splitlines()) if e["kind"] == "fingerprint"}


def test_train_resume_bit_exact(data_dir, tmp_path):
    from maat.train import run_dir, train

    straight = cfg(data_dir, str(tmp_path / "a"))
    assert train(straight)["status"] == "done"

    broken = cfg(data_dir, str(tmp_path / "b"), max_wall_hours=0.0)
    assert train(broken)["status"] == "interrupted"
    assert train(dataclasses.replace(broken, max_wall_hours=1.0))["status"] == "done"

    ra, rb = run_dir(straight), run_dir(broken)
    assert fingerprints(ra) == fingerprints(rb)
    pa = read_table(ra, "panel")
    assert sorted(pa["step"].unique().tolist()) == list(range(0, 25, 2)) and pa.groupby("step").size().nunique() == 1
    ga, gb = read_table(ra, "grid"), read_table(rb, "grid")
    assert len(ga) == len(gb) and (ga.sort_values(["step", "unit_id"])["nll"].to_numpy() == gb.sort_values(["step", "unit_id"])["nll"].to_numpy()).all()
    steps = read_table(rb, "steps")
    assert steps["step"].is_unique and len(steps) == 24
    exp = read_table(rb, "exposure")
    assert exp["unit_id"].notna().all() and len(exp) > 0


def test_fleet_analysis_runs(data_dir, tmp_path):
    from maat.analysis import analyze
    from maat.report import write_report
    from maat.train import train

    for i in range(2):
        train(dataclasses.replace(cfg(data_dir, str(tmp_path)), run_index=i, inclusion_row=i))
    res = analyze(tmp_path / "tiny", strides=(1, 2))
    assert {"impulse", "dating", "membership", "decay"} <= res.keys()
    assert (write_report(res, tmp_path / "report", "tiny")).exists()


def tables_equal(a, b, name):
    ta, tb = read_table(a, name), read_table(b, name)
    keys = [c for c in ("step", "unit_id") if c in ta.columns]
    ta, tb = ta.sort_values(keys).reset_index(drop=True), tb.sort_values(keys).reset_index(drop=True)
    return len(ta) == len(tb) and ta.equals(tb)


def test_crash_between_flush_and_checkpoint(data_dir, tmp_path, monkeypatch):
    import torch

    import maat.train as mt

    control = cfg(data_dir, str(tmp_path / "control"))
    assert mt.train(control)["status"] == "done"

    crashed = cfg(data_dir, str(tmp_path / "crashed"))
    rd = mt.run_dir(crashed)
    backup = tmp_path / "ckpt12.pt"
    real_save = torch.save

    def save(obj, path, *a, **k):
        real_save(obj, path, *a, **k)
        if isinstance(obj, dict) and obj.get("step") == 12 and "optim" in obj:
            shutil.copy(path, backup)

    monkeypatch.setattr(mt.torch, "save", save)
    assert mt.train(crashed)["status"] == "done"
    monkeypatch.setattr(mt.torch, "save", real_save)
    shutil.copy(backup, rd / "ckpt" / "latest.pt")
    (rd / "summary.json").unlink()
    assert mt.train(crashed)["status"] == "done"

    rc = mt.run_dir(control)
    for name in ("steps", "exposure", "grid", "focal", "panel"):
        assert tables_equal(rc, rd, name), name
    assert read_table(rd, "steps")["step"].is_unique
    ta, tb = read_tokens(rc), read_tokens(rd)
    assert len(ta["step"]) == len(tb["step"]) and set(zip(ta["step"].tolist(), ta["unit_id"].tolist(), strict=True)) == set(zip(tb["step"].tolist(), tb["unit_id"].tolist(), strict=True))


def test_panel_tokens_match_panel_stats(data_dir, tmp_path):
    from maat.train import run_dir, train

    c = cfg(data_dir, str(tmp_path))
    train(c)
    tok = read_tokens(run_dir(c))
    panel = read_table(run_dir(c), "panel").set_index(["step", "unit_id"])["nll"]
    assert tok["nll"].dtype == "float16" and tok["nll"].shape[1] == c.model.seq_len
    keys = list(zip(tok["step"].tolist(), tok["unit_id"].tolist(), strict=True))
    assert len(set(keys)) == len(keys) == len(panel)
    means = tok["nll"].astype("float64").mean(1)
    assert abs(means - panel.loc[keys].to_numpy()).max() < 1e-2


def test_wall_hours_accumulate_across_resume(data_dir, tmp_path):
    import dataclasses

    from maat.train import run_dir, train

    broken = cfg(data_dir, str(tmp_path), max_wall_hours=0.0)
    first = train(broken)
    second = train(dataclasses.replace(broken, max_wall_hours=1.0))
    assert first["status"] == "interrupted" and second["status"] == "done"
    segs = json.loads((run_dir(broken) / "wall.json").read_text())
    assert len(segs) == 2
    assert second["wall_hours_total"] == pytest.approx(sum(b - a for a, b in segs) / 3600)
    assert second["wall_hours_total"] > second["wall_hours"]


def test_artifact_upload_failure_is_retried_on_rerun(data_dir, tmp_path, monkeypatch):
    from maat.telemetry import WandbSink
    from maat.train import run_dir, train

    base = cfg(data_dir, str(tmp_path))
    c = dataclasses.replace(base, telemetry=dataclasses.replace(base.telemetry, upload_artifact=True))
    calls = []

    def flaky(self, d, name):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("upload failed")

    monkeypatch.setattr(WandbSink, "artifact", flaky)
    with pytest.raises(RuntimeError, match="upload failed"):
        train(c)
    summary = json.loads((run_dir(c) / "summary.json").read_text())
    assert summary["status"] == "upload_failed" and summary["step"] == c.steps
    assert any(json.loads(ln)["kind"] == "wandb_artifact_failed" for ln in (run_dir(c) / "events.jsonl").read_text().splitlines())
    assert train(c)["status"] == "done" and len(calls) == 2
