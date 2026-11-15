from __future__ import annotations

import json
import math
import os
import signal
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from .config import RunConfig
from .data import Corpus
from .model import GPT, token_nll
from .probe import STATS, ProbeEvaluator
from .schedule import Schedule, build_schedule
from .stream import BatchStream, unit_token_rows
from .telemetry import Health, SpikeDetector, Store, WandbSink, environment, param_fingerprint

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


def lr_at(step: int, cfg: RunConfig) -> float:
    o, T = cfg.optim, cfg.steps
    lo = o.lr * o.min_lr_ratio
    if step < o.warmup_steps:
        return o.lr * (step + 1) / o.warmup_steps
    if o.schedule == "constant":
        return o.lr
    if o.schedule == "cosine":
        p = (step - o.warmup_steps) / max(1, T - o.warmup_steps)
        return lo + 0.5 * (o.lr - lo) * (1 + math.cos(math.pi * min(p, 1.0)))
    if o.schedule == "wsd":
        start = int(T * (1 - o.decay_frac))
        if step < start:
            return o.lr
        return o.lr + (lo - o.lr) * (step - start) / max(1, T - start)
    raise ValueError(o.schedule)


class WallClock:

    def __init__(self, path: Path):
        self.path = path
        self.segments: list[list[float]] = json.loads(path.read_text()) if path.exists() else []
        now = time.time()
        self.segments.append([now, now])
        self._write()

    def _write(self) -> None:
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(self.segments))
        os.replace(tmp, self.path)

    def tick(self) -> None:
        self.segments[-1][1] = time.time()
        self._write()

    @property
    def segment_hours(self) -> float:
        return (self.segments[-1][1] - self.segments[-1][0]) / 3600

    @property
    def total_hours(self) -> float:
        return sum(b - a for a, b in self.segments) / 3600


def run_dir(cfg: RunConfig) -> Path:
    return Path(cfg.out_root) / cfg.experiment / f"r{cfg.run_index:02d}"


def experiment_schedule(cfg: RunConfig, corpus: Corpus, write: bool) -> Schedule:
    sched = build_schedule(cfg.probe, cfg.steps, cfg.batch_rows, len(corpus.probe))
    d = Path(cfg.out_root) / cfg.experiment / "schedule"
    meta = d / "schedule.json"
    if meta.exists():
        saved = json.loads(meta.read_text())["fingerprint"]
        if saved != sched.fingerprint():
            raise RuntimeError(f"schedule fingerprint {sched.fingerprint()} != saved {saved}; fleet configs diverged")
    elif write:
        sched.save(d)
    return sched


def _setup_dist() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return rank, world, device


def _optimizer(model: GPT, cfg: RunConfig, device: torch.device) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and not n.startswith("embed.") else no_decay).append(p)
    o = cfg.optim
    groups = [{"params": decay, "weight_decay": o.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=o.lr, betas=(o.beta1, o.beta2), eps=o.eps, fused=device.type == "cuda")


def _status(units: pd.DataFrame, include: np.ndarray, step: int) -> np.ndarray:
    status = np.where(units["group"].eq("heldout"), "heldout", np.where(include, "in", "out")).astype(object)
    pending = include & (units["first_step"].to_numpy() >= step)
    status[pending] = "in_pending"
    return status


class LiveTrace:
    """Running in-vs-out difference of (unit - partner) NLL gaps per focal lag."""

    def __init__(self, units: pd.DataFrame, include: np.ndarray, lags: tuple[int, ...]):
        self.first = units["first_step"].to_numpy()
        self.partner = units["partner"].to_numpy()
        self.kind = units["kind"].to_numpy()
        self.include = include
        self.lags = set(lags)
        self.acc = defaultdict(lambda: np.zeros(3))

    def update(self, step: int, ids: np.ndarray, nll: np.ndarray) -> None:
        value = dict(zip(ids.tolist(), nll.tolist(), strict=False))
        for u in ids:
            lag = step - self.first[u]
            p = self.partner[u]
            if p < 0 or lag not in self.lags or p not in value:
                continue
            key = (self.kind[u], int(lag), "in" if self.include[u] else "out")
            g = value[int(u)] - value[int(p)]
            self.acc[key] += (1.0, g, g * g)

    def summary(self) -> dict[str, float]:
        out = {}
        for kind in ("natural", "canary"):
            for lag in sorted(self.lags):
                a, b = self.acc.get((kind, lag, "in")), self.acc.get((kind, lag, "out"))
                if a is None or b is None or a[0] < 2 or b[0] < 2:
                    continue
                ma, mb = a[1] / a[0], b[1] / b[0]
                va, vb = a[2] / a[0] - ma**2, b[2] / b[0] - mb**2
                se = math.sqrt(max(va, 0) / a[0] + max(vb, 0) / b[0])
                out[f"trace/{kind}/effect_lag{lag:05d}"] = ma - mb
                out[f"trace/{kind}/z_lag{lag:05d}"] = (ma - mb) / se if se > 0 else float("nan")
        return out


def train(cfg: RunConfig) -> dict:
    rank, world, device = _setup_dist()
    master = rank == 0
    cuda = device.type == "cuda"
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = run_dir(cfg)
    if master:
        out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    store = Store(out, enabled=master)
    clock = WallClock(out / "wall.json") if master else None
    corpus = Corpus.open(cfg.data_dir)
    if corpus.seq_len != cfg.model.seq_len:
        raise ValueError(f"corpus seq_len {corpus.seq_len} != model seq_len {cfg.model.seq_len}")
    sched = experiment_schedule(cfg, corpus, write=master)
    include = sched.inclusion[cfg.inclusion_row]
    text_vocab = corpus.meta.get("vocab", 50256)
    rows = unit_token_rows(corpus, sched, text_vocab, cfg.probe.schedule_seed)

    torch.manual_seed(cfg.model_seed)
    raw = GPT(cfg.model).to(device)
    opt = _optimizer(raw, cfg, device)
    spikes = SpikeDetector(cfg.telemetry.spike_z)
    step = 0
    ckpt_path = out / "ckpt" / "latest.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        spikes.state = ck["spikes"]
        step = ck["step"]
        if master:
            removed = store.truncate_after(step)
            store.event("resume", step, removed_parts=removed)
    env = environment()
    env["corpus"] = {k: corpus.meta.get(k) for k in ("dataset", "seq_len", "file_hashes")}
    if master:
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
        (out / "env.json").write_text(json.dumps(env, indent=2, default=str))
        store.event("start", step, schedule=sched.fingerprint(), n_params=raw.num_params(), world=world)
    wb = WandbSink(cfg, out, env, enabled=master)

    if cfg.compile and cuda:
        torch._dynamo.config.cache_size_limit = 64
        raw.hidden = torch.compile(raw.hidden, dynamic=False)
    model = torch.nn.parallel.DistributedDataParallel(raw, device_ids=[device.index] if cuda else None) if world > 1 else raw
    dtype = DTYPES[cfg.eval_dtype]
    autocast = torch.autocast(device.type, dtype=torch.bfloat16) if cuda else nullcontext()
    evaluate = ProbeEvaluator(raw, rows, device, cfg.eval_rows, dtype, rank, world)
    val_eval = ProbeEvaluator(raw, corpus.val_rows(cfg.val_rows), device, cfg.eval_rows, dtype, rank, world)
    diag_rows = torch.from_numpy(corpus.val_rows(8).astype(np.int64)).to(device)
    health = Health(raw)
    trace = LiveTrace(sched.units, include, cfg.probe.focal_lags)
    stream = BatchStream(corpus, sched, rows, cfg.inclusion_row, cfg.data_seed, rank, world)
    local_rows = cfg.batch_rows // world
    if local_rows % cfg.micro_rows:
        raise ValueError(f"local rows {local_rows} not divisible by micro_rows {cfg.micro_rows}")
    accum = local_rows // cfg.micro_rows
    tokens_per_step = cfg.batch_rows * cfg.model.seq_len
    grid = set(sched.grid.tolist())
    panel_grid = set(sched.panel_grid.tolist())
    panel_ids = sched.panel
    panel_mask = sched.units["panel"].to_numpy()
    tc = cfg.telemetry

    stop = {"flag": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    except ValueError:
        pass
    t_start = time.time()

    def probe_eval(s: int) -> None:
        tables = []
        if s in sched.focal:
            ids, vals = evaluate(sched.focal[s])
            if master:
                trace.update(s, ids, vals[:, 0])
                tables.append(("focal", ids, vals))
        if s in grid:
            on_panel = s in panel_grid
            res = evaluate(sched.units["unit_id"].to_numpy(), tokens=on_panel)
            ids, vals = res[0], res[1]
            if master:
                tables.append(("grid", ids, vals))
                if on_panel:
                    sel = panel_mask[ids]
                    tables.append(("panel", ids[sel], vals[sel]))
                    store.append_tokens("panel_tokens", s, ids[sel], res[2][sel])
                st = _status(sched.units.iloc[ids], include[ids], s)
                kind = sched.units["kind"].to_numpy()[ids]
                reps = sched.units["reps"].to_numpy()[ids]
                df = pd.DataFrame({"kind": kind, "status": st, "reps": reps, "nll": vals[:, 0]})
                agg = df.groupby(["kind", "status"])["nll"].mean()
                logs = {f"grid/{k}/{st_}": v for (k, st_), v in agg.items()}
                for k in ("natural", "canary"):
                    if (k, "in") in agg and (k, "out") in agg:
                        logs[f"grid/{k}/gap_in_minus_out"] = agg[(k, "in")] - agg[(k, "out")]
                wb.log(s, logs)
                store.scalars(s, logs)
        elif s in panel_grid:
            ids, vals, tok = evaluate(panel_ids, tokens=True)
            if master:
                tables.append(("panel", ids, vals))
                store.append_tokens("panel_tokens", s, ids, tok)
        for name, ids, vals in tables:
            df = pd.DataFrame(vals, columns=list(STATS))
            df.insert(0, "unit_id", ids.astype(np.int32))
            df.insert(0, "step", np.int32(s))
            store.append(name, df)

    def save(s: int, final: bool = False) -> None:
        if master:
            store.flush()
            clock.tick()
            (out / "ckpt").mkdir(exist_ok=True)
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": raw.state_dict(), "optim": opt.state_dict(), "step": s, "spikes": spikes.state}, tmp)
            os.replace(tmp, ckpt_path)
            if final or (tc.snapshot_every and s % tc.snapshot_every == 0):
                (out / "snapshots").mkdir(exist_ok=True)
                torch.save({k: v.float() for k, v in raw.state_dict().items()}, out / "snapshots" / f"step{s:08d}.pt")
            store.event("checkpoint", s, final=final)
        if world > 1:
            dist.barrier()

    if step == 0:
        probe_eval(0)
        save(0)

    status = "done"
    s = step - 1
    model.train()
    for batch in stream.iterate(step, cfg.steps):
        s = batch.step
        lr = lr_at(s, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        tokens = batch.tokens.to(device, non_blocking=True)
        row_nll = torch.empty(local_rows, device=device)
        loss_sum = torch.zeros((), device=device)
        for m in range(accum):
            sl = slice(m * cfg.micro_rows, (m + 1) * cfg.micro_rows)
            sync = m == accum - 1 or world == 1
            ctx = model.no_sync() if not sync and world > 1 else nullcontext()
            with ctx, autocast:
                logits = model(tokens[sl, :-1])
                nll = token_nll(logits, tokens[sl, 1:])
                loss = nll.mean()
                if cfg.optim.z_loss:
                    loss = loss + cfg.optim.z_loss * torch.logsumexp(logits.float(), -1).square().mean()
            (loss / accum).backward()
            row_nll[sl] = nll.detach().mean(1)
            loss_sum += nll.detach().mean()
        diag = tc.diag_every and (s + 1) % tc.diag_every == 0
        logs: dict[str, float] = {}
        if diag and master:
            logs.update(health.grads())
            health.snapshot()
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.optim.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        mean_loss = loss_sum / accum
        if world > 1:
            dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
        exp_df = None
        if len(batch.probe_local_rows):
            nll_rows = row_nll[torch.from_numpy(batch.probe_local_rows).to(device)].cpu().numpy()
            exp_df = pd.DataFrame({"step": np.int32(s), "unit_id": batch.probe_unit_ids.astype(np.int32), "slot": batch.probe_slots.astype(np.int32), "nll": nll_rows})
        if world > 1:
            parts: list = [None] * world
            dist.all_gather_object(parts, exp_df)
            exp_df = pd.concat([p for p in parts if p is not None]) if any(p is not None for p in parts) else None
        if master and exp_df is not None:
            store.append("exposure", exp_df)

        probe_eval(s + 1)
        if cfg.val_every and (s + 1) % cfg.val_every == 0:
            _, v = val_eval(np.arange(len(val_eval.rows)))
            logs["val/loss"] = float(v[:, 0].mean())

        if master:
            loss_v, gn_v = float(mean_loss), float(gn)
            store.append("steps", pd.DataFrame({"step": [s], "lr": [lr], "loss": [loss_v], "grad_norm": [gn_v], "digest": [np.uint64(batch.digest)], "bg_digest": [np.uint64(batch.bg_digest)]}))
            for name, x in (("loss", loss_v), ("grad_norm", gn_v)):
                z = spikes(name, x)
                if z is not None:
                    store.event("spike", s, metric=name, value=x, z=z, digest=batch.digest)
                    wb.alert(f"{cfg.run_name}: {name} spike", f"step {s} {name}={x:.4f} z={z:.1f}")
            if not math.isfinite(loss_v):
                store.event("nonfinite", s, loss=loss_v)
                wb.alert(f"{cfg.run_name}: non-finite loss", f"step {s}")
                status = "diverged"
            if diag:
                logs.update(health.updates())
                logs.update(health.activations(raw, diag_rows, dtype))
            if tc.fingerprint_every and (s + 1) % tc.fingerprint_every == 0:
                fp = param_fingerprint(raw)
                store.event("fingerprint", s + 1, params=fp, digest=batch.digest)
                logs["fingerprint/params_lo32"] = int(fp[-8:], 16)
            if s % tc.log_every == 0 or diag:
                logs.update({"train/loss": loss_v, "train/grad_norm": gn_v, "train/lr": lr, "train/tokens": (s + 1) * tokens_per_step})
                logs.update(trace.summary())
            if logs:
                wb.log(s + 1, logs)
                store.scalars(s + 1, logs)
            if (s + 1) % tc.flush_every == 0:
                store.flush()
                clock.tick()

        out_of_time = (time.time() - t_start) / 3600 > cfg.max_wall_hours
        halt = torch.tensor([stop["flag"] or out_of_time or status == "diverged"], device=device)
        if world > 1:
            dist.all_reduce(halt, op=dist.ReduceOp.MAX)
        if (s + 1) % tc.ckpt_every == 0 or bool(halt) or s + 1 == cfg.steps:
            save(s + 1, final=s + 1 == cfg.steps)
        if bool(halt):
            status = status if status == "diverged" else "interrupted"
            break

    summary = {"status": status, "run": cfg.run_name, "step": s + 1, "wall_hours": (time.time() - t_start) / 3600}
    if master:
        clock.tick()
        summary["wall_hours_total"] = clock.total_hours
        summary.update({k: float(v) for k, v in trace.summary().items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        store.event("end", summary["step"], status=status)
        if status == "done" and tc.upload_artifact:
            try:
                wb.artifact(out, f"{cfg.run_name}-telemetry")
            except Exception as e:
                store.event("wandb_artifact_failed", summary["step"], error=repr(e))
                (out / "summary.json").write_text(json.dumps({**summary, "status": "upload_failed"}, indent=2))
                raise
        wb.finish(0 if status != "diverged" else 1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary
