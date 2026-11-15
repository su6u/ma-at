"""Run-local telemetry store.

Layout under run_dir:
  config.json, env.json, events.jsonl, scalars.jsonl
  tables/<name>/<first>-<last>.parquet   per-unit and per-step records
  tables/<name>/<first>-<last>.npz       per-token arrays: step[n], unit_id[n], nll[n, L] float16

Tables in BATCH_KEYED are indexed by batch step s, the others by evaluation step. Resuming from
checkpoint C keeps batch rows s < C and evaluation rows step <= C."""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

BATCH_KEYED = {"steps", "exposure"}
EVENTS_KEPT_ON_RESUME = {"start", "resume", "end"}
EVENTS_BATCH_KEYED = {"spike", "nonfinite"}


def _atomic_write(path: Path, write) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _json_lines(path: Path) -> list[dict]:
    out = []
    for ln in path.read_text().splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


class Store:
    def __init__(self, run_dir: Path, enabled: bool = True):
        self.dir = run_dir
        self.enabled = enabled
        self.buffers: dict[str, list[pd.DataFrame]] = defaultdict(list)
        self.arrays: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
        if enabled:
            (self.dir / "tables").mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, step: int, **data: Any) -> None:
        if not self.enabled:
            return
        rec = {"t": time.time(), "step": step, "kind": kind, **data}
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(rec, default=_jsonable) + "\n")

    def scalars(self, step: int, data: dict[str, float]) -> None:
        if not self.enabled:
            return
        with open(self.dir / "scalars.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **data}, default=_jsonable) + "\n")

    def append(self, table: str, df: pd.DataFrame) -> None:
        if self.enabled and len(df):
            self.buffers[table].append(df)

    def append_tokens(self, table: str, step: int, unit_ids: np.ndarray, nll: np.ndarray) -> None:
        if self.enabled and len(unit_ids):
            self.arrays[table].append({"step": np.full(len(unit_ids), step, dtype=np.int32), "unit_id": unit_ids.astype(np.int32), "nll": nll.astype(np.float16)})

    def flush(self) -> None:
        for name, parts in self.arrays.items():
            if not parts:
                continue
            arr = {k: np.concatenate([p[k] for p in parts]) for k in ("step", "unit_id", "nll")}
            d = self.dir / "tables" / name
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{int(arr['step'].min()):08d}-{int(arr['step'].max()):08d}.npz"
            _atomic_write(path, lambda p: _savez(p, arr))
        self.arrays.clear()
        for name, parts in self.buffers.items():
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            d = self.dir / "tables" / name
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{int(df['step'].min()):08d}-{int(df['step'].max()):08d}.parquet"
            _atomic_write(path, lambda p: df.to_parquet(p, index=False, compression="zstd"))
        self.buffers.clear()

    def truncate_after(self, step: int) -> int:
        changed = 0
        for p in sorted((self.dir / "tables").glob("*/*")):
            if p.suffix not in (".parquet", ".npz") or p.name.startswith("."):
                continue
            limit = step - 1 if p.parent.name in BATCH_KEYED else step
            first, last = (int(x) for x in p.stem.split("-"))
            if last <= limit:
                continue
            changed += 1
            if first > limit:
                p.unlink()
            elif p.suffix == ".parquet":
                df = pd.read_parquet(p)
                df = df[df["step"] <= limit]
                p.unlink()
                if len(df):
                    out = p.with_name(f"{first:08d}-{int(df['step'].max()):08d}.parquet")
                    _atomic_write(out, lambda q: df.to_parquet(q, index=False, compression="zstd"))
            else:
                with np.load(p) as z:
                    arr = {k: z[k] for k in z.files}
                keep = arr["step"] <= limit
                p.unlink()
                if keep.any():
                    arr = {k: v[keep] for k, v in arr.items()}
                    _atomic_write(p.with_name(f"{first:08d}-{int(arr['step'].max()):08d}.npz"), lambda q: _savez(q, arr))
        f = self.dir / "scalars.jsonl"
        if f.exists():
            kept = [r for r in _json_lines(f) if r["step"] <= step]
            _atomic_write(f, lambda p: p.write_text("".join(json.dumps(r) + "\n" for r in kept)))
        f = self.dir / "events.jsonl"
        if f.exists():
            kept = [r for r in _json_lines(f) if r["kind"] in EVENTS_KEPT_ON_RESUME or r["step"] <= (step - 1 if r["kind"] in EVENTS_BATCH_KEYED else step)]
            _atomic_write(f, lambda p: p.write_text("".join(json.dumps(r) + "\n" for r in kept)))
        return changed


def _savez(path: Path, arr: dict[str, np.ndarray]) -> None:
    with open(path, "wb") as f:
        np.savez(f, **arr)


def read_tokens(run_dir: Path, name: str = "panel_tokens") -> dict[str, np.ndarray]:
    parts = sorted((Path(run_dir) / "tables" / name).glob("*.npz"))
    if not parts:
        return {}
    loaded = []
    for p in parts:
        with np.load(p) as z:
            loaded.append({k: z[k] for k in z.files})
    return {k: np.concatenate([x[k] for x in loaded]) for k in ("step", "unit_id", "nll")}


def read_table(run_dir: Path, name: str) -> pd.DataFrame:
    parts = sorted((Path(run_dir) / "tables" / name).glob("*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
    }
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    try:
        env["git"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        env["git"] = os.environ.get("MAAT_GIT_SHA")
    try:
        env["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"], text=True).strip()
    except Exception:
        pass
    try:
        st = os.statvfs("/dev/shm")
        env["shm_gb"] = st.f_frsize * st.f_blocks / 1e9
    except Exception:
        pass
    return env


def param_group_name(name: str) -> str:
    if name.startswith("blocks."):
        i, rest = name.split(".", 2)[1:]
        sub = rest.split(".")[0] + "." + rest.split(".")[1] if rest.startswith(("attn.", "mlp.")) else rest.split(".")[0]
        return f"L{int(i):02d}.{sub}"
    return name.split(".")[0]


@torch.no_grad()
def param_fingerprint(model: torch.nn.Module) -> str:
    """Hash of float64 moments per tensor; identical weights give identical hashes on the same hardware."""
    acc = []
    for _, p in sorted(model.named_parameters(), key=lambda t: t[0]):
        x = p.detach().double().flatten()
        acc.append(torch.stack([x.sum(), x.square().sum(), x.abs().sum(), x[::7].sum()]))
    v = torch.cat(acc).cpu().numpy()
    import xxhash

    return xxhash.xxh64_hexdigest(v.tobytes())


class Health:
    """Per-module gradient, update, activation and attention diagnostics."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.named = [(n, p, param_group_name(n)) for n, p in model.named_parameters()]
        self.before: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def grads(self) -> dict[str, float]:
        sq = defaultdict(float)
        for _n, p, g in self.named:
            if p.grad is not None:
                sq[g] += p.grad.float().square().sum().item()
        return {f"grad_norm/{g}": math.sqrt(v) for g, v in sq.items()}

    @torch.no_grad()
    def snapshot(self) -> None:
        self.before = {n: p.detach().clone() for n, p, _ in self.named}

    @torch.no_grad()
    def updates(self) -> dict[str, float]:
        if not self.before:
            return {}
        du, w = defaultdict(float), defaultdict(float)
        for n, p, g in self.named:
            du[g] += (p.detach().float() - self.before[n].float()).square().sum().item()
            w[g] += self.before[n].float().square().sum().item()
        self.before = {}
        out = {}
        for g in du:
            out[f"update_ratio/{g}"] = math.sqrt(du[g]) / max(math.sqrt(w[g]), 1e-12)
            out[f"param_norm/{g}"] = math.sqrt(w[g])
        return out

    @torch.no_grad()
    def activations(self, raw_model, rows: torch.Tensor, dtype: torch.dtype) -> dict[str, float]:
        """Eager forward on a fixed batch; bypasses torch.compile so attention capture is exact."""
        acts, hooks = {}, []
        for i, b in enumerate(raw_model.blocks):
            hooks.append(b.register_forward_hook(lambda m, a, o, i=i: acts.__setitem__(i, o.float().pow(2).mean().sqrt().item())))
            b.attn.capture = True
        try:
            with torch.autocast(rows.device.type, dtype=dtype, enabled=dtype != torch.float32):
                logits = raw_model.head(type(raw_model).hidden(raw_model, rows[:, :-1]))
        finally:
            for h in hooks:
                h.remove()
            for b in raw_model.blocks:
                b.attn.capture = False
        lf = logits.float()
        out = {f"act_rms/L{i:02d}": v for i, v in acts.items()}
        for i, b in enumerate(raw_model.blocks):
            for k, v in b.attn.stats.items():
                out[f"attn_{k}/L{i:02d}"] = v.max().item() if k == "max_logit" else v.mean().item()
            out[f"attn_entropy_min_head/L{i:02d}"] = b.attn.stats["entropy"].min().item()
            b.attn.stats = {}
        lse = torch.logsumexp(lf, -1)
        out.update({"logits/max": lf.max().item(), "logits/std": lf.std().item(), "logits/lse_mean": lse.mean().item(), "logits/lse_sq_mean": lse.square().mean().item()})
        return out


class SpikeDetector:
    def __init__(self, z: float, beta: float = 0.98, warmup: int = 50):
        self.z, self.beta, self.warmup = z, beta, warmup
        self.state: dict[str, list[float]] = {}

    def __call__(self, name: str, x: float) -> float | None:
        if not math.isfinite(x):
            return float("inf")
        m, v, n = self.state.get(name, [x, 0.0, 0])
        score = (x - m) / math.sqrt(v + 1e-12) if n >= self.warmup else 0.0
        if n < self.warmup or score < self.z:
            m = self.beta * m + (1 - self.beta) * x
            v = self.beta * v + (1 - self.beta) * (x - m) ** 2
        self.state[name] = [m, v, n + 1]
        return score if n >= self.warmup and score >= self.z else None


class WandbSink:
    def __init__(self, cfg, run_dir: Path, env: dict, enabled: bool):
        self.run = None
        if not enabled or cfg.telemetry.wandb_mode == "disabled":
            return
        import wandb

        tc = cfg.telemetry
        id_file = run_dir / "wandb_id"
        run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
        id_file.write_text(run_id)
        self.run = wandb.init(
            project=tc.wandb_project,
            entity=tc.wandb_entity,
            mode=tc.wandb_mode,
            id=run_id,
            resume="allow",
            name=cfg.run_name,
            group=cfg.experiment,
            job_type="train",
            dir=str(run_dir),
            config={**cfg.to_dict(), "env": env},
            tags=[cfg.experiment.split("/")[0], f"incl{cfg.inclusion_row}"],
        )
        self.run.define_metric("step")
        self.run.define_metric("*", step_metric="step")
        for k, s in (("train/loss", "min"), ("val/loss", "min"), ("train/grad_norm", "max")):
            self.run.define_metric(k, step_metric="step", summary=s)
        self._wandb = wandb

    def log(self, step: int, data: dict[str, Any]) -> None:
        if self.run:
            self.run.log({"step": step, **data})

    def alert(self, title: str, text: str) -> None:
        if self.run:
            try:
                self.run.alert(title=title, text=text, level=self._wandb.AlertLevel.WARN, wait_duration=300)
            except Exception:
                pass

    def artifact(self, run_dir: Path, name: str) -> None:
        if not self.run:
            return
        art = self._wandb.Artifact(name.replace("/", "-"), type="telemetry")
        for sub in ("tables", "config.json", "env.json", "events.jsonl", "scalars.jsonl", "summary.json"):
            p = run_dir / sub
            if p.is_dir():
                art.add_dir(str(p), name=sub)
            elif p.exists():
                art.add_file(str(p))
        self.run.log_artifact(art)

    def finish(self, exit_code: int = 0) -> None:
        if self.run:
            try:
                self.run.finish(exit_code=exit_code)
            except Exception:
                pass
