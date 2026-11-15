import dataclasses

import torch

from maat.experiments import LR, MODELS
from maat.model import GPT


def test_presets_are_valid_and_sized():
    expected = {"m30": 30e6, "m125": 125e6, "m350": 350e6, "m1b": 1.0e9}
    assert set(LR) == set(MODELS)
    for name, cfg in MODELS.items():
        assert cfg.d_model % cfg.n_heads == 0 and (cfg.d_model // cfg.n_heads) % 2 == 0
        with torch.device("meta"):
            n = GPT(cfg).num_params()
        assert 0.9 * expected[name] < n < 1.1 * expected[name], (name, n)


def test_experiment_registry(monkeypatch):
    from maat.experiments import launches

    monkeypatch.setenv("MAAT_ROOT", "/tmp/maat-root")
    core, replay = launches("e1-core"), launches("e0-replay")
    assert len(core) == 8 and len(launches("e2-m350")) == 8 and len(launches("e2-m1b")) == 4
    assert core[0].cfg.out_root == "/tmp/maat-root/runs" and core[0].cfg.data_dir.startswith("/tmp/maat-root/data")
    assert {lc.cfg.steps * lc.cfg.batch_rows * lc.cfg.model.seq_len for lc in core} == {24_000 * 4 * 512}
    p = launches("e2-m1b")[0].cfg.probe
    assert (p.panel_size, p.panel_every, p.grid_every) == (256, 20, 1000)
    noise = launches("e0-noise")
    assert [lc.cfg.experiment for lc in replay] == ["e0-replay-m125"] * 2
    assert all(r.cfg.deterministic and dataclasses.replace(r.cfg, experiment=n.cfg.experiment) == n.cfg for r, n in zip(replay, noise[:2], strict=True))


def test_fleets_measure_every_placebo_lag():
    from maat.analysis import PLACEBO_LAGS
    from maat.experiments import launches

    for name in ("e0-noise", "e1-core", "e2-m350", "e2-m1b"):
        assert set(PLACEBO_LAGS) <= set(launches(name)[0].cfg.probe.focal_lags), name
