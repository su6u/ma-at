"""Exposure schedule shared by every run of an experiment.

Each probe unit owns fixed (step, row) slots. Run k trains on the unit iff inclusion[k, u];
otherwise the slot holds a filler row. Runs are split into contiguous seed strata (run k is in
stratum k * strata // fleet_size); inclusion is balanced within every stratum, so in-vs-out
contrasts can be formed inside one training trajectory and replicated across trajectories. Background chunks are identical across runs, so
in-vs-out comparisons at the same step isolate the causal effect of exposure.

Step convention: theta_s are the weights after s updates; update s consumes batch s.
An exposure at step t is first visible in theta_{t+1}; focal lag 0 evaluates theta_t.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ProbeConfig
from .data import EOT, TOKEN_DTYPE

KINDS = ("natural", "canary")
GROUPS = ("fleet", "heldout")


@dataclass
class Schedule:
    units: pd.DataFrame
    exposures: pd.DataFrame
    inclusion: np.ndarray
    focal: dict[int, np.ndarray]
    grid: np.ndarray
    steps: int
    batch_rows: int
    panel_grid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    strata: int = 1

    def stratum(self, row: int) -> int:
        return row * self.strata // self.inclusion.shape[0]

    @property
    def panel(self) -> np.ndarray:
        return np.flatnonzero(self.units["panel"].to_numpy())

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(pd.util.hash_pandas_object(self.units, index=False).values.tobytes())
        h.update(pd.util.hash_pandas_object(self.exposures, index=False).values.tobytes())
        h.update(np.ascontiguousarray(self.inclusion).tobytes())
        h.update(np.ascontiguousarray(self.panel_grid, dtype=np.int64).tobytes())
        h.update(np.int64(self.strata).tobytes())
        return h.hexdigest()[:16]

    def slots_at(self, step: int) -> pd.DataFrame:
        lo, hi = self._step_index[step], self._step_index[step + 1]
        return self.exposures.iloc[lo:hi]

    def __post_init__(self):
        self.exposures = self.exposures.sort_values(["step", "row"], kind="stable").reset_index(drop=True)
        self._step_index = np.searchsorted(self.exposures["step"].to_numpy(), np.arange(self.steps + 2))

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.units.to_parquet(d / "units.parquet")
        self.exposures.to_parquet(d / "exposures.parquet")
        np.save(d / "inclusion.npy", self.inclusion)
        meta = {"fingerprint": self.fingerprint(), "steps": self.steps, "batch_rows": self.batch_rows, "panel_grid": self.panel_grid.tolist(), "strata": self.strata}
        (d / "schedule.json").write_text(json.dumps(meta))


def build_schedule(cfg: ProbeConfig, steps: int, batch_rows: int, n_probe_pool: int) -> Schedule:
    rng = np.random.default_rng([cfg.schedule_seed, 0x4D414154])
    records = []
    for reps, n in sorted(cfg.reps.items()):
        records += [("natural", "fleet", reps)] * n
    records += [("canary", "fleet", 1)] * cfg.n_canary
    records += [("natural", "heldout", 0)] * cfg.n_heldout
    records += [("canary", "heldout", 0)] * max(1, cfg.n_canary // 4)
    units = pd.DataFrame(records, columns=["kind", "group", "reps"])
    units["unit_id"] = np.arange(len(units), dtype=np.int64)

    nat = units["kind"].eq("natural").to_numpy()
    if nat.sum() > n_probe_pool:
        raise ValueError(f"need {nat.sum()} natural probe rows, pool has {n_probe_pool}")
    pool_idx = np.full(len(units), -1, dtype=np.int64)
    pool_idx[nat] = rng.choice(n_probe_pool, size=int(nat.sum()), replace=False)
    pool_idx[~nat] = np.arange(int((~nat).sum()))
    units["pool_index"] = pool_idx

    exposures = _assign_slots(rng, units["unit_id"].to_numpy(), units["reps"].to_numpy(), steps, batch_rows, min(cfg.max_probe_rows_per_step, batch_rows))
    exposures["slot"] = np.arange(len(exposures), dtype=np.int64)

    first = exposures.groupby("unit_id")["step"].min()
    last = exposures.groupby("unit_id")["step"].max()
    units["first_step"] = units["unit_id"].map(first).fillna(-1).astype(np.int64)
    units["last_step"] = units["unit_id"].map(last).fillna(-1).astype(np.int64)

    k, n_strata = cfg.fleet_size, cfg.strata
    if k % n_strata:
        raise ValueError(f"fleet_size={k} not divisible by strata={n_strata}")
    per = k // n_strata
    n_in = int(round(cfg.p_include * per))
    if not 0 < n_in < per:
        raise ValueError(f"each stratum of {per} runs needs at least one in and one out run")
    inclusion = np.zeros((k, len(units)), dtype=bool)
    fleet = units["group"].eq("fleet").to_numpy()
    for u in np.flatnonzero(fleet):
        for st in range(n_strata):
            inclusion[st * per + rng.choice(per, size=n_in, replace=False), u] = True

    partner = np.full(len(units), -1, dtype=np.int64)
    for kind in KINDS:
        src = np.flatnonzero(fleet & units["kind"].eq(kind).to_numpy())
        dst = np.flatnonzero(~fleet & units["kind"].eq(kind).to_numpy())
        partner[src] = rng.choice(dst, size=len(src), replace=True)
    units["partner"] = partner

    focal_units = units[fleet & (units["reps"] <= cfg.focal_max_reps)]
    focal: dict[int, list[np.ndarray]] = {}
    lags = np.asarray(cfg.focal_lags)
    for u, t, p in zip(focal_units["unit_id"], focal_units["first_step"], focal_units["partner"], strict=False):
        for s in t + lags:
            if 0 <= s <= steps:
                focal.setdefault(int(s), []).append(np.array([u, p]))
    focal_arr = {s: np.unique(np.concatenate(v)) for s, v in focal.items()}
    units["panel"] = _panel(rng, units, cfg.panel_size)
    grid = np.unique(np.append(np.arange(0, steps + 1, cfg.grid_every), steps))
    panel_grid = np.unique(np.append(np.arange(0, steps + 1, cfg.panel_every), steps)) if cfg.panel_size else np.zeros(0, dtype=np.int64)
    return Schedule(units, exposures, inclusion, focal_arr, grid, steps, batch_rows, panel_grid, n_strata)


def _assign_slots(rng: np.random.Generator, unit_ids: np.ndarray, reps: np.ndarray, steps: int, batch_rows: int, cap: int) -> pd.DataFrame:
    """Each exposure gets a step with at most `cap` probe rows; a unit's reps land on distinct steps.
    Steps are a random permutation of a capacity-limited pool, so each exposure step is uniform marginally."""
    need = int(reps.sum())
    if need > steps * cap:
        raise ValueError(f"{need} probe slots exceed capacity {steps} steps x {cap} rows")
    if reps.max(initial=0) > steps:
        raise ValueError(f"reps={reps.max()} exceeds steps={steps}")
    pool = rng.permutation(np.repeat(np.arange(steps, dtype=np.int64), cap))
    out_u, out_r, out_s = [], [], []
    pos = 0
    for u, r in zip(unit_ids, reps, strict=True):
        if r == 0:
            continue
        take = pool[pos : pos + r]
        while len(np.unique(take)) < r:
            j = int(np.flatnonzero(np.r_[False, np.diff(np.sort(take)) == 0])[0])
            dup = np.sort(take)[j]
            i = pos + int(np.flatnonzero(take == dup)[-1])
            cand = pos + r + np.flatnonzero(~np.isin(pool[pos + r :], take))
            k = int(rng.choice(cand))
            pool[i], pool[k] = pool[k], pool[i]
            take = pool[pos : pos + r]
        out_u.append(np.full(r, u))
        out_r.append(np.arange(r))
        out_s.append(np.sort(take))
        pos += r
    ex = pd.DataFrame({"unit_id": np.concatenate(out_u), "rep": np.concatenate(out_r), "step": np.concatenate(out_s)})
    ex = ex.sort_values(["step", "unit_id"], kind="stable").reset_index(drop=True)
    counts = ex.groupby("step").size()
    rows = np.empty(len(ex), dtype=np.int64)
    at = 0
    for c in counts.to_numpy():
        rows[at : at + c] = rng.choice(batch_rows, size=c, replace=False)
        at += c
    ex["row"] = rows
    return ex


PANEL_MIX = (("natural", "fleet", 0.60), ("canary", "fleet", 0.15), ("natural", "heldout", 0.20), ("canary", "heldout", 0.05))


def _panel(rng: np.random.Generator, units: pd.DataFrame, size: int) -> np.ndarray:
    """Fixed subset evaluated every `panel_every` steps: the dense-checkpoint auditor's view."""
    flag = np.zeros(len(units), dtype=bool)
    if not size:
        return flag
    for kind, group, frac in PANEL_MIX:
        pool = np.flatnonzero(units["kind"].eq(kind).to_numpy() & units["group"].eq(group).to_numpy() & (units["reps"].to_numpy() <= 1))
        n = min(len(pool), int(round(frac * size)))
        flag[rng.choice(pool, size=n, replace=False)] = True
    return flag


def canary_rows(n: int, seq_len: int, text_vocab: int, seed: int) -> np.ndarray:
    """Uniform random tokens over ids [0, text_vocab), which excludes EOT for GPT-2 (EOT=50256)."""
    rng = np.random.default_rng([seed, 0xC4A9])
    toks = rng.integers(0, min(text_vocab, EOT), size=(n, seq_len), dtype=np.int64)
    return np.concatenate([np.full((n, 1), EOT), toks], axis=1).astype(TOKEN_DTYPE)
