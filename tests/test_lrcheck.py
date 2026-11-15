import json

from maat.experiments import LR, launches
from maat.lrcheck import lr_report


def fake_run(d, lr, final, spikes=0):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"experiment": "e0-lr-m125", "optim": {"lr": lr}}))
    (d / "scalars.jsonl").write_text("".join(json.dumps({"step": s, "val/loss": final + (3000 - s) / 1000}) + "\n" for s in (1000, 2000, 3000)))
    (d / "events.jsonl").write_text("".join(json.dumps({"kind": "spike"}) + "\n" for _ in range(spikes)))
    (d / "summary.json").write_text(json.dumps({"status": "done"}))


def test_lr_decision_rule(tmp_path):
    base = LR["m125"]
    fake_run(tmp_path / "a" / "r00", base / 2, 4.00)
    fake_run(tmp_path / "a" / "r01", base, 3.90)
    fake_run(tmp_path / "a" / "r02", base * 2, 3.50, spikes=2)
    assert set(lr_report([str(tmp_path / "a")])["decision"]) == {f"keep {base:g}"}
    fake_run(tmp_path / "b" / "r00", base / 2, 3.70)
    fake_run(tmp_path / "b" / "r01", base, 3.90)
    assert set(lr_report([str(tmp_path / "b")])["decision"]) == {f"use {base / 2:g}"}


def test_lr_sweep_preset():
    ls = launches("e0-lr")
    assert len(ls) == 9 and {lc.cfg.optim.schedule for lc in ls} == {"wsd"}
    for size in ("m125", "m350", "m1b"):
        lrs = sorted(lc.cfg.optim.lr for lc in ls if lc.cfg.experiment == f"e0-lr-{size}")
        assert lrs == [LR[size] * m for m in (0.5, 1.0, 2.0)]
