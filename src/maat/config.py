from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, get_type_hints


def maat_root() -> str:
    return os.environ.get("MAAT_ROOT", "artifacts")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    seq_len: int = 1024
    ffn_dim: int = 2048
    rope_base: float = 10000.0
    qk_norm: bool = True
    init_std: float = 0.02


@dataclass(frozen=True)
class OptimConfig:
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 700
    schedule: str = "cosine"
    decay_frac: float = 0.2
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    z_loss: float = 0.0


@dataclass(frozen=True)
class ProbeConfig:
    reps: dict[int, int] = field(default_factory=lambda: {1: 12288, 2: 1024, 4: 1024, 8: 1024, 16: 1024})
    n_canary: int = 1024
    n_heldout: int = 4096
    fleet_size: int = 8
    strata: int = 1
    p_include: float = 0.5
    focal_lags: tuple[int, ...] = (-256, -16, -1, 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    focal_max_reps: int = 1
    grid_every: int = 100
    panel_size: int = 0
    panel_every: int = 10
    max_probe_rows_per_step: int = 2
    schedule_seed: int = 0


@dataclass(frozen=True)
class TelemetryConfig:
    log_every: int = 10
    diag_every: int = 100
    ckpt_every: int = 500
    snapshot_every: int = 1000
    fingerprint_every: int = 250
    flush_every: int = 200
    spike_z: float = 6.0
    wandb_project: str = "maat"
    wandb_entity: str | None = None
    wandb_mode: str = "online"
    upload_artifact: bool = True


@dataclass(frozen=True)
class RunConfig:
    experiment: str
    run_index: int = 0
    inclusion_row: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    steps: int = 20000
    batch_rows: int = 256
    micro_rows: int = 16
    eval_rows: int = 64
    val_every: int = 250
    val_rows: int = 256
    model_seed: int = 0
    data_seed: int = 0
    deterministic: bool = False
    compile: bool = True
    eval_dtype: str = "bfloat16"
    max_wall_hours: float = 11.0
    data_dir: str = field(default_factory=lambda: f"{maat_root()}/data/fineweb-edu-10BT-L1024")
    out_root: str = field(default_factory=lambda: f"{maat_root()}/runs")

    @property
    def run_name(self) -> str:
        return f"{self.experiment}/r{self.run_index:02d}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    def fingerprint(self, *keys: str) -> str:
        d = self.to_dict()
        payload = {k: d[k] for k in keys} if keys else d
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def from_dict(cls, data: dict[str, Any]):
    hints = get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value, tp = data[f.name], hints[f.name]
        if dataclasses.is_dataclass(tp):
            value = from_dict(tp, value)
        elif f.name == "reps":
            value = {int(k): int(v) for k, v in value.items()}
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)


def replace(cfg, **changes):
    return dataclasses.replace(cfg, **changes)
