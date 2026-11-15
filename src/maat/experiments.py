"""Experiment registry. Each experiment is a list of runs sharing one exposure schedule.

Regime: ~50M tokens per run, single epoch, 24k optimizer steps of 4 x 512 tokens, at most one
probe row per step. Models are over-parameterized relative to data on purpose (stronger traces);
results are an upper bound on leakage, not a model of compute-optimal pretraining.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ModelConfig, OptimConfig, ProbeConfig, RunConfig, TelemetryConfig, maat_root, replace

SEQ_LEN = 512
BATCH_ROWS = 4
STEPS = 24_000

MODELS = {
    "m30": ModelConfig(d_model=384, n_layers=6, n_heads=6, ffn_dim=1024, seq_len=SEQ_LEN),
    "m125": ModelConfig(d_model=768, n_layers=12, n_heads=12, ffn_dim=2048, seq_len=SEQ_LEN),
    "m350": ModelConfig(d_model=1024, n_layers=24, n_heads=16, ffn_dim=2816, seq_len=SEQ_LEN),
    "m1b": ModelConfig(d_model=2048, n_layers=18, n_heads=16, ffn_dim=5632, seq_len=SEQ_LEN),
}
LR = {"m30": 6e-4, "m125": 3e-4, "m350": 2e-4, "m1b": 1.5e-4}


def beta2_for(tokens_per_step: int, ref_beta2: float = 0.95, ref_tokens: int = 512 * 1024) -> float:
    """Hold the second-moment half-life fixed in tokens (Marek et al. 2025, arXiv:2507.07101)."""
    half_life = ref_tokens * math.log(0.5) / math.log(ref_beta2)
    return round(0.5 ** (tokens_per_step / half_life), 6)


TELEMETRY = TelemetryConfig(log_every=25, diag_every=250, ckpt_every=1000, snapshot_every=2000, fingerprint_every=250, flush_every=500)
PROBE = ProbeConfig(
    reps={1: 8192, 4: 512, 16: 256},
    n_canary=1024,
    n_heldout=4096,
    fleet_size=8,
    focal_lags=(0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
    grid_every=500,
    panel_size=512,
    panel_every=10,
    max_probe_rows_per_step=1,
)


@dataclass(frozen=True)
class Launch:
    cfg: RunConfig
    gpus: int = 1


def _base(name: str, size: str, fleet: int, steps: int = STEPS, probe: ProbeConfig = PROBE, strata: int = 1, **kw) -> RunConfig:
    root = maat_root()
    tokens = BATCH_ROWS * SEQ_LEN
    optim = OptimConfig(lr=LR[size], warmup_steps=500, beta2=beta2_for(tokens))
    return RunConfig(
        experiment=name,
        model=MODELS[size],
        optim=optim,
        probe=replace(probe, fleet_size=fleet, strata=strata),
        telemetry=kw.pop("telemetry", TELEMETRY),
        steps=steps,
        batch_rows=BATCH_ROWS,
        micro_rows=BATCH_ROWS,
        eval_rows=128,
        val_every=kw.pop("val_every", 500),
        val_rows=256,
        max_wall_hours=23.0,
        data_dir=f"{root}/data/fineweb-edu-10BT-L512",
        out_root=f"{root}/runs",
        **kw,
    )


def _fleet(cfg: RunConfig) -> list[Launch]:
    """Run i belongs to stratum i * strata // K; each stratum has its own init and data-order seed."""
    k, n = cfg.probe.fleet_size, cfg.probe.strata
    out = []
    for i in range(k):
        st = i * n // k
        out.append(Launch(replace(cfg, run_index=i, inclusion_row=i, model_seed=cfg.model_seed + st, data_seed=cfg.data_seed + st)))
    return out


def smoke(out_root: str, data_dir: str) -> list[Launch]:
    cfg = RunConfig(
        experiment="smoke",
        model=ModelConfig(vocab_size=50304, d_model=64, n_layers=2, n_heads=2, seq_len=64, ffn_dim=128),
        optim=OptimConfig(lr=3e-3, warmup_steps=20),
        probe=ProbeConfig(reps={1: 192, 4: 32}, n_canary=32, n_heldout=96, fleet_size=2, focal_lags=(0, 1, 2, 4, 8, 16, 32, 64), grid_every=50, panel_size=64, panel_every=5),
        telemetry=TelemetryConfig(log_every=10, diag_every=50, ckpt_every=100, snapshot_every=100, fingerprint_every=50, flush_every=50, upload_artifact=False),
        steps=300,
        batch_rows=32,
        micro_rows=16,
        eval_rows=64,
        val_every=50,
        val_rows=32,
        data_dir=data_dir,
        out_root=out_root,
    )
    return _fleet(cfg)


def _noise() -> list[Launch]:
    """Noise floor at the core config, 6k steps. r00/r01: deterministic replay (fingerprints must match).
    r02: nondeterministic kernels. r03/r04: data-order / init seed. r05: other inclusion row. r06: torch.compile."""
    probe = replace(PROBE, reps={1: 2048, 4: 256}, n_canary=256, n_heldout=1024, panel_size=256, focal_lags=tuple(x for x in PROBE.focal_lags if x <= 4096))
    cfg = replace(_base("e0-noise-m125", "m125", fleet=2, steps=6000, probe=probe), compile=False)
    det = replace(cfg, deterministic=True)
    runs = [
        replace(det, run_index=0),
        replace(det, run_index=1),
        replace(cfg, run_index=2),
        replace(cfg, run_index=3, data_seed=1),
        replace(cfg, run_index=4, model_seed=1),
        replace(cfg, run_index=5, inclusion_row=1),
        replace(cfg, run_index=6, compile=True),
    ]
    return [Launch(r) for r in runs]


PROBE_E2 = replace(PROBE, panel_size=256, panel_every=20, grid_every=1000)


def _replay() -> list[Launch]:
    """Deterministic replay pair (E0 r00/r01) for checking the noise floor on a second GPU type."""
    return [Launch(replace(lc.cfg, experiment="e0-replay-m125")) for lc in _noise()[:2]]


LR_MULTS = (0.5, 1.0, 2.0)


def _lr_sweep() -> list[Launch]:
    """LR sanity: 3 LRs (0.5x, 1x, 2x the preset) per size, 3k steps with WSD (decay over the last 20%),
    minimal probes. Decision rule in lrcheck.lr_report."""
    probe = ProbeConfig(reps={1: 256}, n_canary=0, n_heldout=64, fleet_size=2, focal_lags=(0, 1, 2, 4, 8), grid_every=1000, panel_size=0)
    tele = replace(TELEMETRY, snapshot_every=0, ckpt_every=1000)
    out = []
    for size in ("m125", "m350", "m1b"):
        cfg = _base(f"e0-lr-{size}", size, fleet=2, steps=3000, probe=probe, telemetry=tele, val_every=250)
        for i, mult in enumerate(LR_MULTS):
            optim = replace(cfg.optim, lr=LR[size] * mult, schedule="wsd", decay_frac=0.2)
            out.append(Launch(replace(cfg, run_index=i, optim=optim)))
    return out


def smoke_root() -> str:
    return f"{maat_root()}/smoke"


REGISTRY = {
    "smoke": lambda: smoke(f"{smoke_root()}/runs", f"{smoke_root()}/data"),
    "e0-noise": _noise,
    "e0-replay": _replay,
    "e0-lr": _lr_sweep,
    "e1-core": lambda: _fleet(_base("e1-core-m125", "m125", fleet=8, strata=2)),
    "e2-m350": lambda: _fleet(_base("e2-scale-m350", "m350", fleet=8, probe=PROBE_E2, strata=2)),
    "e2-m1b": lambda: _fleet(_base("e2-scale-m1b", "m1b", fleet=4, probe=PROBE_E2, strata=2)),
}


def launches(name: str) -> list[Launch]:
    return REGISTRY[name]()
