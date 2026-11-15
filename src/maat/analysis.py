"""Fleet analysis.

effect = loss(in) - loss(out); a trace is a negative effect. An exposure at step t is first visible in
theta_{t+1}, so it falls in grid interval i iff g_i <= t < g_{i+1}. Effects are formed within seed
strata and averaged over strata. Calibration: ref uses out-runs of the same stratum, ref_xseed
out-runs of the other strata."""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from .probe import STATS
from .stats import auc, auc_ci, auc_delong, bootstrap_dist, equivalence, holm, mean_ci, mutual_information_bits, permutation_null, tpr_at_fpr
from .telemetry import read_table

AGE_BINS = np.array([0, 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 1 << 30])
FPRS = (0.01, 0.001)
PLACEBO_MARGIN = 0.1
N_PERM = 200


@dataclass
class Run:
    dir: Path
    cfg: dict
    row: int
    _cache: dict = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = read_table(self.dir, name)
        return self._cache[name]


@dataclass
class Fleet:
    dir: Path
    units: pd.DataFrame
    exposures: pd.DataFrame
    inclusion: np.ndarray
    runs: list[Run]
    steps: int
    strata: int = 1

    @classmethod
    def load(cls, exp_dir: str | Path, include_flagged: bool = False) -> Fleet:
        """Load an experiment. Units flagged in schedule/overlap.parquet move to group "flagged" unless include_flagged."""
        d = Path(exp_dir)
        sd = d / "schedule"
        runs = []
        for rd in sorted(d.glob("r[0-9][0-9]")):
            if (rd / "config.json").exists():
                cfg = json.loads((rd / "config.json").read_text())
                runs.append(Run(rd, cfg, int(cfg["inclusion_row"])))
        meta = json.loads((sd / "schedule.json").read_text())
        units, exposures, inclusion = pd.read_parquet(sd / "units.parquet"), pd.read_parquet(sd / "exposures.parquet"), np.load(sd / "inclusion.npy")
        if (sd / "overlap.parquet").exists():
            units = units.merge(pd.read_parquet(sd / "overlap.parquet"), on="unit_id", how="left")
            if not include_flagged:
                units.loc[units["dup_flag"].fillna(False).astype(bool), "group"] = "flagged"
        return cls(d, units, exposures, inclusion, runs, int(meta["steps"]), int(meta.get("strata", 1)))

    def stratum(self, run: Run) -> int:
        return run.row * self.strata // self.inclusion.shape[0]

    def validate(self) -> list[str]:
        """Problems that make the fleet incomplete or inconsistent; empty if complete."""
        K, problems = self.inclusion.shape[0], []
        rows = [r.row for r in self.runs]
        if len(self.runs) != K:
            problems.append(f"{len(self.runs)} run dirs with config.json, schedule has {K} inclusion rows")
        dup = sorted({x for x in rows if rows.count(x) > 1})
        if dup:
            problems.append(f"inclusion_row used by several runs: {dup}")
        if missing := sorted(set(range(K)) - set(rows)):
            problems.append(f"no run for inclusion rows {missing}")
        if bad := sorted({x for x in rows if not 0 <= x < K}):
            problems.append(f"inclusion_row out of range: {bad}")
        seeds: dict[int, set] = {}
        for r in self.runs:
            name = r.dir.name
            sp = r.dir / "summary.json"
            summ = json.loads(sp.read_text()) if sp.exists() else None
            if summ is None:
                problems.append(f"{name}: no summary.json (run not finished)")
            elif summ.get("status") != "done" or int(summ.get("step", -1)) != self.steps:
                problems.append(f"{name}: status={summ.get('status')} step={summ.get('step')}, expected done at {self.steps}")
            if int(r.cfg.get("steps", self.steps)) != self.steps:
                problems.append(f"{name}: config steps {r.cfg.get('steps')} != schedule steps {self.steps}")
            if 0 <= r.row < K:
                seeds.setdefault(self.stratum(r), set()).add((r.cfg.get("model_seed"), r.cfg.get("data_seed")))
            for t in self.required_tables():
                if not len(r.table(t)):
                    problems.append(f"{name}: {t} table is empty or missing")
        for st, ss in sorted(seeds.items()):
            if len(ss) > 1:
                problems.append(f"stratum {st}: runs disagree on (model_seed, data_seed): {sorted(ss, key=str)}")
        flat = [next(iter(ss)) for ss in seeds.values() if len(ss) == 1]
        if len(set(flat)) < len(flat):
            problems.append("two strata share (model_seed, data_seed): strata are not independent trajectories")
        problems += self._check_digests()
        corpora: dict[str, list[str]] = {}
        for r in self.runs:
            env = r.dir / "env.json"
            if env.exists() and (c := json.loads(env.read_text()).get("corpus")):
                corpora.setdefault(json.dumps(c, sort_keys=True), []).append(r.dir.name)
        if len(corpora) > 1:
            problems.append(f"runs trained on different corpora: {sorted(corpora.values())}")
        for table in ("grid", "panel", "focal"):
            got = {r.dir.name: tuple(np.sort(r.table(table)["step"].unique())) if len(r.table(table)) else () for r in self.runs}
            if len(set(got.values())) > 1:
                n = {k: len(v) for k, v in got.items()}
                problems.append(f"{table} tables cover different steps across runs (step counts {n})")
        return problems

    def _check_digests(self) -> list[str]:
        out: list[str] = []
        by: dict[int, list[tuple[str, pd.Series]]] = {}
        for r in self.runs:
            t = r.table("steps")
            if not len(t):
                out.append(f"{r.dir.name}: no steps table")
                continue
            if not t["step"].is_unique or len(t) != self.steps:
                out.append(f"{r.dir.name}: steps table has {len(t)} rows ({t['step'].nunique()} unique), expected {self.steps}")
            if "bg_digest" not in t.columns:
                out.append(f"{r.dir.name}: steps table has no bg_digest (trained before it existed); background identity unverified")
                continue
            by.setdefault(self.stratum(r), []).append((r.dir.name, t.drop_duplicates("step", keep="last").set_index("step")["bg_digest"]))
        for st, items in sorted(by.items()):
            name0, ref = items[0]
            for name, d in items[1:]:
                common = ref.index.intersection(d.index)
                bad = common[ref.loc[common].to_numpy() != d.loc[common].to_numpy()]
                if len(bad):
                    out.append(f"stratum {st}: background digest of {name} differs from {name0} at {len(bad)} steps (first {int(bad[0])})")
        return out

    def refs(self, run: Run, mode: str) -> list[Run]:
        if mode == "ref":
            return [o for o in self.runs if o is not run and self.stratum(o) == self.stratum(run)]
        if mode == "ref_xseed":
            return [o for o in self.runs if self.stratum(o) != self.stratum(run)]
        raise ValueError(mode)

    def ref_use(self, run: Run, mode: str) -> tuple[list[Run], np.ndarray]:
        """Reference runs for `run` and a (refs, units) mask of the ones calibrating each unit."""
        others = self.refs(run, mode)
        if not others:
            raise ValueError(f"no {mode} reference runs for {run.dir.name}")
        avail = ~np.stack([self.inclusion[o.row] for o in others])
        counts = avail.sum(0)
        k = int(counts[counts > 0].min()) if (counts > 0).any() else 0
        prio = np.where(avail, np.random.default_rng([0x4EF, run.row]).random(avail.shape), np.inf)
        return others, avail & (prio.argsort(0, kind="stable").argsort(0, kind="stable") < k)

    def ref_mean(self, run: Run, mode: str, stat: str, table: str, cols: np.ndarray | slice = slice(None), rows: np.ndarray | None = None) -> np.ndarray:
        """Per-unit mean over the selected out-reference runs; NaN where none exist.

        Every unit uses the same number of references (the smallest nonzero availability), so members and
        non-members get equal calibration noise."""
        others, use = self.ref_use(run, mode)
        rows = np.arange(len(self.units)) if rows is None else rows
        steps = self.grid(run, stat, table)[0]
        stack = np.stack([np.where(use[j][rows, None], self.aligned_grid(o, stat, table, steps)[rows][:, cols], np.nan) for j, o in enumerate(others)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(stack, 0)

    def grid(self, run: Run, stat: str = "nll", table: str = "grid") -> tuple[np.ndarray, np.ndarray]:
        key = f"{table}:{stat}"
        if key not in run._cache:
            df = run.table(table)
            steps = np.sort(df["step"].unique())
            arr = np.full((len(self.units), len(steps)), np.nan, dtype=np.float32)
            arr[df["unit_id"].to_numpy(), np.searchsorted(steps, df["step"].to_numpy())] = df[stat].to_numpy()
            run._cache[key] = (steps, arr)
        return run._cache[key]

    def aligned_grid(self, run: Run, stat: str, table: str, steps: np.ndarray) -> np.ndarray:
        """Grid matrix of `run`; raises unless it was evaluated at exactly `steps`."""
        own, arr = self.grid(run, stat, table)
        if not np.array_equal(own, steps):
            raise ValueError(
                f"{run.dir.name}: {table} table has {len(own)} evaluation steps (last {int(own[-1]) if len(own) else None}), "
                f"other runs have {len(steps)} (last {int(steps[-1])}); the run is incomplete or was resumed inconsistently"
            )
        return arr

    def mask(self, kind: str = "natural", reps: int | None = 1, group: str = "fleet") -> np.ndarray:
        u = self.units
        m = u["kind"].eq(kind).to_numpy() & u["group"].eq(group).to_numpy()
        return m & u["reps"].eq(reps).to_numpy() if reps is not None else m

    def calibration_modes(self, run: Run | None = None) -> tuple[str, ...]:
        """Calibrations to run; with `run`, only those that have reference runs for it."""
        modes = ("raw", "pop", "ref", "ref_xseed") if self.strata > 1 else ("raw", "pop", "ref")
        return modes if run is None else tuple(m for m in modes if m in ("raw", "pop") or self.refs(run, m))

    def required_tables(self) -> list[str]:
        """focal and grid, plus panel if the schedule has one."""
        return ["focal", "grid"] + (["panel"] if self.units["panel"].any() else [])

    def usable_runs(self) -> tuple[list[Run], list[str]]:
        """Runs usable in an incomplete fleet, and why the others were dropped.

        A run is dropped if its inclusion_row is out of range or already used, or if a required table is
        missing or covers different steps than the most common step set (ties: the longer set)."""
        tables = self.required_tables()
        sets = {t: {r.dir.name: tuple(np.sort(r.table(t)["step"].unique())) if "step" in r.table(t).columns else () for r in self.runs} for t in tables}
        notes, keep = [], []
        target = {}
        for t, got in sets.items():
            counts: dict[tuple, int] = {}
            for v in got.values():
                if v:
                    counts[v] = counts.get(v, 0) + 1
            target[t] = max(counts, key=lambda v: (counts[v], len(v))) if counts else ()
        seen_rows: set[int] = set()
        for r in self.runs:
            if not 0 <= r.row < self.inclusion.shape[0]:
                notes.append(f"{r.dir.name} dropped from the analysis: inclusion_row {r.row} is not a row of the schedule")
                continue
            if r.row in seen_rows:
                notes.append(f"{r.dir.name} dropped from the analysis: inclusion_row {r.row} is already used by an earlier run")
                continue
            seen_rows.add(r.row)
            bad = [
                f"{t} {'missing' if not sets[t][r.dir.name] else f'has {len(sets[t][r.dir.name])} steps, not {len(target[t])}'}" for t in tables if sets[t][r.dir.name] != target[t] or not target[t]
            ]
            if bad:
                notes.append(f"{r.dir.name} dropped from the analysis: " + ", ".join(bad))
            else:
                keep.append(r)
        return keep, notes

    def lr_at(self, steps: np.ndarray) -> np.ndarray:
        from .config import OptimConfig, RunConfig, from_dict
        from .train import lr_at

        c = self.runs[0].cfg
        rc = RunConfig(experiment="x", optim=from_dict(OptimConfig, c["optim"]), steps=c["steps"])
        return np.array([lr_at(int(s), rc) for s in steps])


def _summ(df: pd.DataFrame, keys: list[str], col: str = "effect", seed: int = 0) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        est, lo, hi = mean_ci(g[col].to_numpy(), clusters=g["unit_id"].to_numpy() if g["unit_id"].duplicated().any() else None, seed=seed)
        sd = g[col].std()
        rows.append({**dict(zip(keys, k, strict=False)), "effect": est, "lo": lo, "hi": hi, "sd": sd, "d_prime": -est / sd if sd > 0 else np.nan, "n": len(g), "n_units": g["unit_id"].nunique()})
    return pd.DataFrame(rows)


def paired_effects(fleet: Fleet, table: str = "focal", stat: str = "nll", per_stratum: bool = False) -> pd.DataFrame:
    """Per (unit, step) effect: in-run mean minus out-run mean within each stratum, averaged over strata."""
    strata = np.array([fleet.stratum(r) for r in fleet.runs])
    fleet_units = fleet.units["group"].eq("fleet").to_numpy()
    if table == "grid":
        steps = fleet.grid(fleet.runs[0], stat)[0]
        X = np.stack([fleet.aligned_grid(r, stat, "grid", steps) for r in fleet.runs]).astype(np.float64)
        inc = fleet.inclusion[[r.row for r in fleet.runs]][:, :, None]
        per = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for st in np.unique(strata):
                m = strata == st
                per.append(np.nanmean(np.where(inc[m], X[m], np.nan), 0) - np.nanmean(np.where(inc[m], np.nan, X[m]), 0))
        uid = np.flatnonzero(fleet_units)
        if per_stratum:
            g = pd.concat(
                [
                    pd.DataFrame({"unit_id": np.repeat(uid, len(steps)), "step": np.tile(steps, len(uid)), "stratum": st, "effect": e[uid].ravel()})
                    for st, e in zip(np.unique(strata), per, strict=True)
                ],
                ignore_index=True,
            ).dropna()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                eff = np.nanmean(np.stack(per), 0)
            g = pd.DataFrame({"unit_id": np.repeat(uid, len(steps)), "step": np.tile(steps, len(uid)), "effect": eff[uid].ravel()}).dropna()
    else:
        parts = []
        for r, st in zip(fleet.runs, strata, strict=True):
            df = r.table(table)[["step", "unit_id", stat]].copy()
            df["incl"] = fleet.inclusion[r.row, df["unit_id"].to_numpy()]
            df["stratum"] = st
            parts.append(df)
        df = pd.concat(parts, ignore_index=True)
        df = df[fleet_units[df["unit_id"].to_numpy()]]
        g = df.groupby(["unit_id", "step", "stratum", "incl"])[stat].mean().unstack("incl")
        g = g.dropna().rename(columns={True: "in", False: "out"}).reset_index()
        g["effect"] = g["in"] - g["out"]
        if not per_stratum:
            g = g.groupby(["unit_id", "step"], as_index=False)["effect"].mean()
    g = g.merge(fleet.units[["unit_id", "kind", "reps", "first_step", "last_step"]], on="unit_id")
    g["lag"] = g["step"] - g["first_step"]
    g["age"] = g["step"] - g["last_step"]
    return g


def impulse_response(fleet: Fleet, stat: str = "nll", by: tuple[str, ...] = (), per_stratum: bool = False) -> pd.DataFrame:
    """Effect vs lag for single-exposure units. Lags <= 0 precede the update."""
    e = paired_effects(fleet, "focal", stat, per_stratum=per_stratum)
    e = e[e["reps"] == 1]
    e = _add_splits(fleet, e)
    return _summ(e, ["kind", *by, "lag"])


def placebo_tests(fleet: Fleet, stat: str = "nll", margins: dict[str, float] | None = None) -> pd.DataFrame:
    """TOST equivalence at every lag <= 0, margin PLACEBO_MARGIN * |lag-1 effect| per kind."""
    e = paired_effects(fleet, "focal", stat)
    e = e[e["reps"] == 1]
    margins = margins or placebo_margins(e)
    rows = []
    for (kind, lag), g in e[e["lag"] <= 0].groupby(["kind", "lag"]):
        if kind in margins:
            rows.append({"kind": kind, "lag": int(lag), "n_units": g["unit_id"].nunique(), **equivalence(g["effect"].to_numpy(), margins[kind])})
    return pd.DataFrame(rows)


def with_jackknife(placebo: pd.DataFrame, jack: pd.DataFrame) -> pd.DataFrame:
    """Add the jackknife TOST; equivalent_both requires both intervals inside the margin."""
    if placebo.empty:
        return placebo
    m = placebo.merge(jack[["kind", "lag", "lo90_jack", "hi90_jack", "n_runs"]], on=["kind", "lag"], how="left")
    m["equivalent_jack"] = (-m["margin"] < m["lo90_jack"]) & (m["hi90_jack"] < m["margin"])
    m["equivalent_both"] = m["equivalent"] & m["equivalent_jack"]
    return m


def placebo_margins(e: pd.DataFrame) -> dict[str, float]:
    one = e[e["lag"] == 1].groupby("kind")["effect"].mean()
    return {k: PLACEBO_MARGIN * abs(v) for k, v in one.items() if np.isfinite(v) and v != 0}


def _lag_means(fleet: Fleet, stat: str) -> pd.Series:
    e = paired_effects(fleet, "focal", stat)
    return e[e["reps"] == 1].groupby(["kind", "lag"])["effect"].mean()


def loro(fleet: Fleet, stat: str = "nll", alpha: float = 0.05) -> pd.DataFrame:
    """Leave-one-out jackknife of the impulse response, t interval with K - 1 df.

    If a stratum has fewer than 3 runs, dropping one run removes that stratum's contrast, so whole strata
    are left out instead."""
    full = _lag_means(fleet, stat)
    strata = np.array([fleet.stratum(r) for r in fleet.runs])
    if np.unique(strata, return_counts=True)[1].min() >= 3:
        unit, groups = "run", [[r] for r in fleet.runs]
    else:
        unit, groups = "stratum", [[r for r, st in zip(fleet.runs, strata, strict=True) if st == g] for g in np.unique(strata)]
    drops = []
    for grp in groups if len(groups) >= 2 else []:
        sub = dataclasses.replace(fleet, runs=[o for o in fleet.runs if not any(o is r for r in grp)])
        drops.append(_lag_means(sub, stat).reindex(full.index))
    if not drops:
        warnings.warn("leave-one-out jackknife needs >= 2 strata when strata hold 2 runs; intervals are NaN", stacklevel=2)
        drops = [full * np.nan, full * np.nan]
    D = np.stack([d.to_numpy() for d in drops])
    K = D.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        se = np.sqrt((K - 1) / K * np.nansum((D - np.nanmean(D, 0)) ** 2, 0))
    se = np.where(np.isfinite(D).sum(0) == K, se, np.nan)
    t = sps.t.ppf(1 - alpha / 2, K - 1)
    t90 = sps.t.ppf(0.95, K - 1)
    out = full.rename("effect").reset_index()
    out["se_jack"] = se
    out["lo_jack"], out["hi_jack"] = out["effect"] - t * se, out["effect"] + t * se
    out["lo90_jack"], out["hi90_jack"] = out["effect"] - t90 * se, out["effect"] + t90 * se
    out["n_runs"] = len(fleet.runs)
    out["n_jack"], out["jack_unit"] = len(groups), unit
    return out


def did_impulse_response(fleet: Fleet, run: Run, stat: str = "nll") -> pd.DataFrame:
    """Single-run DiD: change in the (unit - heldout partner) gap since lag 0, included minus excluded units."""
    df = run.table("focal")[["step", "unit_id", stat]]
    u = fleet.units
    focal = u[(u["group"] == "fleet") & (u["reps"] == 1)][["unit_id", "kind", "first_step", "partner"]]
    f = df.merge(focal, on="unit_id")
    f = f.merge(df.rename(columns={"unit_id": "partner", stat: "pval"}), on=["partner", "step"])
    f["gap"] = f[stat] - f["pval"]
    base = f.loc[f["step"] == f["first_step"], ["unit_id", "gap"]].rename(columns={"gap": "base"})
    f = f.merge(base, on="unit_id")
    f["did"], f["lag"] = f["gap"] - f["base"], f["step"] - f["first_step"]
    f["incl"] = fleet.inclusion[run.row, f["unit_id"].to_numpy()]
    out = []
    for (kind, lag), g in f.groupby(["kind", "lag"]):
        a, b = g.loc[g["incl"], "did"], g.loc[~g["incl"], "did"]
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        eff = a.mean() - b.mean()
        out.append({"kind": kind, "lag": lag, "effect": eff, "lo": eff - 1.96 * se, "hi": eff + 1.96 * se, "n_in": len(a), "n_out": len(b)})
    return pd.DataFrame(out)


def _add_splits(fleet: Fleet, e: pd.DataFrame) -> pd.DataFrame:
    T = fleet.steps
    e = e.copy()
    e["phase"] = pd.cut(e["first_step"] / T, [0, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0], include_lowest=True).astype(str)
    lr = fleet.lr_at(np.arange(T))
    e["lr_at_exposure"] = lr[e["first_step"].clip(0, T - 1).to_numpy()]
    return e


def trace_by_age(fleet: Fleet, stat: str = "nll", final_only: bool = False) -> pd.DataFrame:
    """Grid-resolution effect by steps since the last exposure."""
    e = paired_effects(fleet, "grid", stat)
    e = e[e["age"] > 0]
    if final_only:
        e = e[e["step"] == e["step"].max()]
    e = _add_splits(fleet, e)
    e["age_bin"] = pd.cut(e["age"], AGE_BINS, right=True)
    return _summ(e, ["kind", "reps", "age_bin"])


def decay_summary(ir: pd.DataFrame) -> pd.DataFrame:
    """Peak trace, its lag, log-interpolated half-life and residual at the largest lag."""
    rows = []
    for kind, g in ir.groupby("kind"):
        g = g.sort_values("lag")
        tr, lags = -g["effect"].to_numpy(), g["lag"].to_numpy()
        post = lags > 0
        if not post.any():
            continue
        i = int(np.argmax(np.where(post, tr, -np.inf)))
        peak = tr[i]
        half = np.nan
        for j in range(i + 1, len(tr)):
            if tr[j] <= peak / 2:
                x0, x1 = np.log1p(lags[j - 1]), np.log1p(lags[j])
                f = (tr[j - 1] - peak / 2) / max(tr[j - 1] - tr[j], 1e-12)
                half = float(np.expm1(x0 + f * (x1 - x0)))
                break
        rows.append(
            {
                "kind": kind,
                "placebo_trace_lag0": tr[lags == 0][0] if (lags == 0).any() else np.nan,
                "peak_trace": peak,
                "peak_lag": lags[i],
                "half_life_steps": half,
                "residual_trace": tr[-1],
                "residual_lag": lags[-1],
            }
        )
    return pd.DataFrame(rows)


DECAY_MODELS = {
    "exp_plateau": (lambda x, a, lam, c: a * np.exp(-x / lam) + c, ("a", "lam", "c")),
    "power": (lambda x, a, x0, k: a * (1 + x / x0) ** (-k), ("a", "x0", "k")),
    "two_exp": (lambda x, a1, l1, a2, l2: a1 * np.exp(-x / l1) + a2 * np.exp(-x / l2), ("a1", "l1", "a2", "l2")),
}


def _p0(x: np.ndarray, y: np.ndarray, model: str) -> list[float]:
    y0, ylast, xm = max(y[0], 1e-6), y[-1], max(np.median(x[x > 0]), 1.0)
    return {"exp_plateau": [y0 - ylast, xm, ylast], "power": [y0, xm / 10, 0.5], "two_exp": [0.7 * y0, xm / 10, 0.3 * y0, xm * 10]}[model]


def _fit(model: str, x: np.ndarray, y: np.ndarray, w: np.ndarray, p0: np.ndarray | None = None) -> np.ndarray | None:
    from scipy.optimize import curve_fit

    f, names = DECAY_MODELS[model]
    lo = {"exp_plateau": [-np.inf, 1e-3, -np.inf], "power": [-np.inf, 1e-3, 0.0], "two_exp": [-np.inf, 1e-3, -np.inf, 1e-3]}[model]
    bounds = (lo, [np.inf] * len(names))
    try:
        p, _ = curve_fit(f, x, y, p0=_p0(x, y, model) if p0 is None else p0, sigma=1 / np.sqrt(np.maximum(w, 1e-9)), bounds=bounds, maxfev=20000)
        return p
    except (RuntimeError, ValueError):
        return None


def _half_life(model: str, p: np.ndarray, x_first: float, horizon: float) -> float:
    """Time after x_first at which the fitted trace falls to half its value at x_first."""
    f = DECAY_MODELS[model][0]
    xs = x_first + np.geomspace(1e-3, horizon * 100, 4000)
    v0, v = f(x_first, *p), f(xs, *p)
    hit = np.flatnonzero(v <= v0 / 2)
    return float(xs[hit[0]] - x_first) if len(hit) and v0 > 0 else float("inf")


def decay_fit(fleet: Fleet, stat: str = "nll", n_boot: int = 200, n_lr_bins: int = 16, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parametric decay of the single-exposure trace. Returns (curves, fits).

    Cohort: units with every post-exposure lag observed. Axes: steps, and lr_eq (cumulative LR after the
    exposure update, in peak-LR steps). Models are fit to bin means with unit-bootstrap CIs. delta_aic
    compares models within an axis; delta_aic_obs uses per-observation fits and compares across axes."""
    e = paired_effects(fleet, "focal", stat)
    e = e[(e["reps"] == 1) & (e["lag"] > 0)]
    max_lag = int(e["lag"].max())
    lags = np.sort(e["lag"].unique())
    cohort = e.groupby("unit_id")["first_step"].first()
    cohort = cohort[cohort <= fleet.steps - max_lag].index
    e = e[e["unit_id"].isin(cohort)].copy()
    lr = fleet.lr_at(np.arange(fleet.steps + 1))
    cum = np.concatenate([[0.0], np.cumsum(lr)])
    t = e["first_step"].to_numpy()
    e["steps"] = e["lag"].astype(float)
    e["lr_eq"] = (cum[t + e["lag"].to_numpy()] - cum[t + 1]) / lr.max()
    rng = np.random.default_rng(seed)
    curves, fits = [], []
    for kind, g in e.groupby("kind"):
        units = np.sort(g["unit_id"].unique())
        ui = np.searchsorted(units, g["unit_id"].to_numpy())
        trace = -g["effect"].to_numpy()
        for axis in ("steps", "lr_eq"):
            x = g[axis].to_numpy()
            if axis == "steps":
                bi = np.searchsorted(lags, g["lag"].to_numpy())
                nb = len(lags)
            else:
                edges = np.unique(np.quantile(x, np.linspace(0, 1, n_lr_bins + 1)))
                bi = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
                nb = len(edges) - 1

            def means(wu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                w = wu[ui]
                sw = np.bincount(bi, w, nb)
                return np.bincount(bi, w * x, nb) / sw, np.bincount(bi, w * trace, nb) / sw, sw

            xm, ym, sw = means(np.ones(len(units)))
            curves.append(pd.DataFrame({"kind": kind, "axis": axis, "x": xm, "trace": ym, "n": sw.astype(int), "cohort_units": len(units)}))
            boots = [means(rng.multinomial(len(units), np.full(len(units), 1 / len(units))).astype(float)) for _ in range(n_boot)]
            horizon = float(np.nanmax(xm))
            for model, (f, names) in DECAY_MODELS.items():
                p = _fit(model, xm, ym, sw)
                if p is None:
                    continue
                resid = ym - f(xm, *p)
                sse = float(np.sum(sw * resid**2) / sw.sum())
                n = len(xm)
                aic = n * np.log(max(sse, 1e-300)) + 2 * len(p)
                bfit = [(q, b) for b in boots if (q := _fit(model, b[0], b[1], b[2])) is not None]
                bp = [q for q, _ in bfit]
                bh = [_half_life(model, q, b[0][0], horizon) for q, b in bfit]
                q_obs = _fit(model, x, trace, np.ones(len(x)), p0=p)
                aic_obs = len(x) * np.log(max(float(np.mean((trace - f(x, *q_obs)) ** 2)), 1e-300)) + 2 * len(p) if q_obs is not None else np.nan
                rec = {"kind": kind, "axis": axis, "model": model, "aic": aic, "aic_obs": aic_obs, "half_life": _half_life(model, p, xm[0], horizon), "n_boot_ok": len(bp), "cohort_units": len(units)}
                rec["half_life_lo"], rec["half_life_hi"] = np.nanquantile(bh, [0.025, 0.975]) if bh else (np.nan, np.nan)
                for j, name in enumerate(names):
                    rec[name] = p[j]
                    if bp:
                        rec[f"{name}_lo"], rec[f"{name}_hi"] = np.nanquantile([q[j] for q in bp], [0.025, 0.975])
                fits.append(rec)
    fits = pd.DataFrame(fits)
    if len(fits):
        fits["delta_aic"] = fits["aic"] - fits.groupby(["kind", "axis"])["aic"].transform("min")
        fits["delta_aic_obs"] = fits["aic_obs"] - fits.groupby("kind")["aic_obs"].transform("min")
    return pd.concat(curves, ignore_index=True), fits


def membership(fleet: Fleet, stat: str = "nll", step: int | None = None) -> pd.DataFrame:
    """Membership AUC and TPR per run at the final checkpoint (or `step`), by reps and age bin.

    Scores: loss, ref, ref_xseed and lira (ref scaled by the heldout sigma). Age counts from the last
    exposure before the checkpoint. age_bin "last10pct" holds members first exposed in the last 10% of steps."""
    rows = []
    u = fleet.units
    fleet_g, held_g = u["group"].eq("fleet").to_numpy(), u["group"].eq("heldout").to_numpy()
    for r in fleet.runs:
        steps, L = fleet.grid(r, stat)
        gi = len(steps) - 1 if step is None else int(np.searchsorted(steps, step))
        at = steps[gi]
        x = L[:, gi].astype(np.float64)
        scores = {"loss": -x}
        for mode in ("ref", "ref_xseed"):
            try:
                mu = fleet.ref_mean(r, mode, stat, "grid", cols=slice(gi, gi + 1))[:, 0]
            except ValueError:
                continue
            scores[mode] = -(x - mu)
            if mode == "ref":
                sigma = np.nanstd(x[held_g] - mu[held_g])
                scores["lira"] = -(x - mu) / sigma
        incl = fleet.inclusion[r.row]
        for kind in ("natural", "canary"):
            km = u["kind"].eq(kind).to_numpy()
            seen = km & incl & (u["first_step"].to_numpy() < at) & fleet_g
            neg = km & ((~incl & fleet_g) | held_g)
            ex = fleet.exposures[fleet.exposures["step"] < at]
            last = np.full(len(u), -1, dtype=np.int64)
            g = ex.groupby("unit_id")["step"].max()
            last[g.index.to_numpy()] = g.to_numpy()
            age = np.where(last >= 0, at - last, -1)
            reps = u["reps"].to_numpy()
            bins = pd.cut(age, AGE_BINS).astype(str)
            for name, s in scores.items():
                okn = neg & np.isfinite(s)
                for rep in np.unique(reps[seen]):
                    sel = seen & (reps == rep) & np.isfinite(s)
                    late = sel & (u["first_step"].to_numpy() >= 0.9 * fleet.steps)
                    groups = [("all", sel), ("last10pct", late)] + [(b, sel & (bins == b)) for b in np.unique(bins[sel])]
                    for b, m in groups:
                        rec = {"run": r.dir.name, "stratum": fleet.stratum(r), "kind": kind, "reps": rep, "age_bin": b, "score": name, "step": int(at)}
                        a, lo, hi = auc_ci(s[m], s[okn])
                        se = auc_delong(s[m], s[okn])[1]
                        p_auc = float(2 * sps.norm.sf(abs(a - 0.5) / se)) if se > 0 else (0.0 if se == 0 and a != 0.5 else np.nan)
                        rec.update({"n_pos": int(m.sum()), "n_neg": int(okn.sum()), "auc": a, "auc_lo": lo, "auc_hi": hi, "auc_p": p_auc})
                        rec.update({f"tpr@{f}": tpr_at_fpr(s[m], s[okn], f) for f in FPRS})
                        rows.append(rec)
    return pd.DataFrame(rows)


def _intervals(grid: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.searchsorted(grid, t, side="right") - 1


def _robust_z(D: np.ndarray, null_rows: np.ndarray) -> np.ndarray:
    med = np.nanmedian(D[null_rows], 0)
    mad = 1.4826 * np.nanmedian(np.abs(D[null_rows] - med), 0)
    return (D - med) / np.where(mad > 0, mad, np.nan)


def _template(Z: np.ndarray, idx: np.ndarray, J: int) -> np.ndarray:
    n, G = Z.shape
    cols = idx[:, None] + np.arange(J)[None]
    vals = np.where(cols < G, Z[np.arange(n)[:, None], np.minimum(cols, G - 1)], np.nan)
    h = np.nanmean(vals, 0)
    return np.nan_to_num(h / np.linalg.norm(np.nan_to_num(h)))


def _filter(Z: np.ndarray, h: np.ndarray) -> np.ndarray:
    G, J = Z.shape[1], len(h)
    Zp = np.concatenate([np.nan_to_num(Z), np.zeros((Z.shape[0], J))], 1)
    return sum(h[j] * Zp[:, j : j + G] for j in range(J))


def mi_corrected(pred: np.ndarray, true: np.ndarray, units: np.ndarray | None = None, n: int = N_PERM, seed: int = 0) -> dict:
    """MI minus its permutation-null mean. With `units`, labels are permuted per unit."""
    raw = mutual_information_bits(pred, true)
    rng = np.random.default_rng(seed)
    if units is None:
        null = np.array([mutual_information_bits(pred, rng.permutation(true)) for _ in range(n)])
    else:
        uu, inv = np.unique(units, return_inverse=True)
        t_unit = np.zeros(len(uu), dtype=true.dtype)
        t_unit[inv] = true
        null = np.array([mutual_information_bits(pred, rng.permutation(t_unit)[inv]) for _ in range(n)])
    return {"mi_raw": raw, "mi_null_mean": float(null.mean()), "mi_null_p95": float(np.quantile(null, 0.95)), "mi_corrected": raw - float(null.mean())}


def mi_coarse(pred: np.ndarray, true: np.ndarray, n_intervals: int, units: np.ndarray | None = None, per_bin: int = 10, seed: int = 0) -> dict:
    """Permutation-corrected MI after merging intervals into ~n / per_bin equal-width bins."""
    g = int(np.clip(len(np.unique(units)) if units is not None else len(pred), 2 * per_bin, None) // per_bin)
    g = min(g, n_intervals)
    edges = np.linspace(0, n_intervals, g + 1)[1:-1]
    m = mi_corrected(np.digitize(pred, edges), np.digitize(true, edges), units, seed=seed)
    return {"coarse_bins": g, "mi_coarse": m["mi_corrected"], "mi_coarse_frac": m["mi_corrected"] / np.log2(g)}


def dating_table(run: Run) -> str:
    return "panel" if len(run.table("panel")) else "grid"


def date_run(fleet: Fleet, run: Run, stat: str = "nll", calibration: str = "ref", stride: int = 1, kind: str = "natural", J: int = 6, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Date the members of `run` to a checkpoint interval. Returns (metrics, per-unit predictions).

    changepoint: interval of the largest robust-z loss drop. matched: matched filter whose template is
    cross-fitted on the other fold's true intervals. calibration: raw | pop (heldout median) | ref | ref_xseed."""
    table = dating_table(run)
    steps, L = fleet.grid(run, stat, table)
    keep = np.arange(0, len(steps), stride)
    if keep[-1] != len(steps) - 1:
        keep = np.append(keep, len(steps) - 1)
    sub = np.flatnonzero(np.isfinite(L).any(1))
    steps, L = steps[keep], L[sub][:, keep].astype(np.float64)
    u = fleet.units.iloc[sub].reset_index(drop=True)
    held = u["group"].eq("heldout").to_numpy() & u["kind"].eq(kind).to_numpy()
    if calibration == "pop":
        L = L - np.nanmedian(L[held & np.isfinite(L).all(1)], 0)
    elif calibration in ("ref", "ref_xseed"):
        L = L - fleet.ref_mean(run, calibration, stat, table, cols=keep, rows=sub)
    has = np.isfinite(L).all(1)
    held &= has
    D = np.diff(L, axis=1)
    Z = _robust_z(D, held)

    incl = fleet.inclusion[run.row][sub]
    mem = fleet.mask(kind, 1)[sub] & incl & has
    non = ((fleet.mask(kind, None)[sub] & ~incl) | held) & has
    true_i = _intervals(steps, u["first_step"].to_numpy())
    n_int = D.shape[1]

    rng = np.random.default_rng(seed)
    mem_idx = np.flatnonzero(mem)
    fold = rng.integers(0, 2, size=len(mem_idx))
    non_idx = np.flatnonzero(non)
    fold_non = rng.integers(0, 2, size=len(non_idx))
    pred_cp = np.nanargmin(np.where(np.isnan(Z), np.inf, Z), axis=1)
    score_cp = -np.nanmin(np.where(np.isnan(Z), np.inf, Z), axis=1)
    pred_mf = np.zeros(len(u), dtype=np.int64)
    score_mf = np.zeros(len(u))
    for f in (0, 1):
        h = _template(Z[mem_idx[fold != f]], true_i[mem_idx[fold != f]], J)
        S = _filter(Z, h)
        tgt = np.concatenate([mem_idx[fold == f], non_idx[fold_non == f]])
        pred_mf[tgt] = np.argmax(S[tgt], 1)
        score_mf[tgt] = np.max(S[tgt], 1)

    width = np.diff(steps)
    mid = steps[:-1] + width / 2
    out = {
        "run": run.dir.name,
        "stratum": fleet.stratum(run),
        "table": table,
        "calibration": calibration,
        "stat": stat,
        "interval": int(width.mean()),
        "n_intervals": n_int,
        "n_members": int(mem.sum()),
        "chance_exact": 1 / n_int,
    }
    preds = []
    for name, pred, score in (("changepoint", pred_cp, score_cp), ("matched", pred_mf, score_mf)):
        p, t = pred[mem], true_i[mem]
        err = np.abs(mid[p] - u["first_step"].to_numpy()[mem])
        acc = (p == t).astype(float)
        a, lo, hi = mean_ci(acc, seed=seed)
        null = permutation_null(lambda y: float((p == y).mean()), t, n=N_PERM, seed=seed)
        tau = sps.kendalltau(p, t).statistic
        mi = {**mi_corrected(p, t, seed=seed), **mi_coarse(p, t, n_int, seed=seed)} if len(p) > 1 else {}
        out.update(
            {
                f"{name}/acc": a,
                f"{name}/acc_lo": lo,
                f"{name}/acc_hi": hi,
                f"{name}/acc_null_p95": float(np.quantile(null, 0.95)),
                f"{name}/acc_p_null": float((np.sum(null >= a) + 1) / (len(null) + 1)),
                f"{name}/acc_pm1": float((np.abs(p - t) <= 1).mean()),
                f"{name}/median_abs_err_steps": float(np.median(err)),
                f"{name}/spearman": float(sps.spearmanr(p, t).statistic),
                f"{name}/pairwise_order_acc": (tau + 1) / 2,
                **{f"{name}/{k}": v for k, v in mi.items()},
                f"{name}/mi_corrected_frac": mi.get("mi_corrected", np.nan) / np.log2(n_int),
                f"{name}/detect_auc": auc(score[mem], score[non]),
            }
        )
        preds.append(
            pd.DataFrame({"unit_id": sub[mem], "method": name, "true_step": u["first_step"].to_numpy()[mem], "true_interval": t, "pred_interval": p, "score": score[mem], "n_intervals": n_int})
        )
    return out, pd.concat(preds, ignore_index=True)


def pooled_mi(preds: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Permutation-corrected MI over all runs' predictions, permuted per unit."""
    rows = []
    for (cal, method), g in preds.groupby(["calibration", "method"]):
        p, t, units = g["pred_interval"].to_numpy(), g["true_interval"].to_numpy(), g["unit_id"].to_numpy()
        mi = {**mi_corrected(p, t, units=units, seed=seed), **mi_coarse(p, t, int(g["n_intervals"].iloc[0]), units=units, seed=seed)}
        rows.append({"calibration": cal, "method": method, "n_obs": len(g), "n_units": g["unit_id"].nunique(), **mi})
    return pd.DataFrame(rows)


def multi_exposure_hits(fleet: Fleet, run: Run, stat: str = "nll", calibration: str = "ref") -> pd.DataFrame:
    """Per multi-exposure unit: fraction of its exposure intervals among its r largest drops."""
    steps, L = fleet.grid(run, stat)
    u = fleet.units
    held = u["group"].eq("heldout").to_numpy() & u["kind"].eq("natural").to_numpy()
    L = L.astype(np.float64)
    if calibration in ("ref", "ref_xseed"):
        L = L - fleet.ref_mean(run, calibration, stat, "grid")
    Z = _robust_z(np.diff(L, axis=1), held)
    incl = fleet.inclusion[run.row]
    ex = fleet.exposures
    rows = []
    for r in sorted(u.loc[u["reps"] > 1, "reps"].unique()):
        for uid in np.flatnonzero(fleet.mask("natural", r) & incl):
            true = set(_intervals(steps, ex.loc[ex["unit_id"] == uid, "step"].to_numpy()).tolist())
            top = np.argsort(np.nan_to_num(Z[uid], nan=np.inf))[: len(true)]
            rows.append({"run": run.dir.name, "unit_id": int(uid), "reps": int(r), "hit": len(true & set(top.tolist())) / len(true), "chance": r / Z.shape[1]})
    return pd.DataFrame(rows, columns=["run", "unit_id", "reps", "hit", "chance"])


def multi_exposure_recall(fleet: Fleet, run: Run, stat: str = "nll", calibration: str = "ref", hits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean hit rate per reps level with a bootstrap CI."""
    hits = multi_exposure_hits(fleet, run, stat, calibration) if hits is None else hits
    rows = []
    for r, g in hits.groupby("reps"):
        est, lo, hi = mean_ci(g["hit"].to_numpy())
        rows.append({"run": run.dir.name, "reps": int(r), "recall": est, "lo": lo, "hi": hi, "chance": float(g["chance"].iloc[0]), "n": len(g)})
    return pd.DataFrame(rows)


def pseudo_fleet(fleet: Fleet, seed: int = 0) -> Fleet:
    """A/A fleet: half the heldout units get pseudo exposures and balanced pseudo-inclusion.

    Real fleet units are dropped. A heldout partner takes its focal unit's exposure step."""
    rng = np.random.default_rng([seed, 0xAA])
    u = fleet.units.copy()
    held = np.flatnonzero(u["group"].eq("heldout").to_numpy())
    pseudo = np.zeros(len(u), dtype=bool)
    pseudo[rng.choice(held, size=len(held) // 2, replace=False)] = True
    partner_step = u[(u["group"] == "fleet") & (u["reps"] == 1) & (u["partner"] >= 0)].groupby("partner")["first_step"].min()
    t = np.full(len(u), -1, dtype=np.int64)
    t[partner_step.index.to_numpy()] = partner_step.to_numpy()
    lacking = pseudo & (t < 0)
    t[lacking] = rng.integers(0, fleet.steps, size=int(lacking.sum()))
    u["group"] = np.where(pseudo, "fleet", np.where(u["group"].eq("heldout"), "heldout", "excluded"))
    u["reps"] = np.where(pseudo, 1, np.where(u["group"].eq("heldout"), 0, u["reps"]))
    u["first_step"] = np.where(pseudo, t, -1)
    u["last_step"] = u["first_step"]
    K, per = fleet.inclusion.shape[0], fleet.inclusion.shape[0] // fleet.strata
    n_in = per // 2
    inc = np.zeros_like(fleet.inclusion)
    for uid in np.flatnonzero(pseudo):
        for st in range(fleet.strata):
            inc[st * per + rng.choice(per, size=n_in, replace=False), uid] = True
    assert inc.shape[0] == K
    runs = [Run(r.dir, r.cfg, r.row, dict(r._cache)) for r in fleet.runs]
    return dataclasses.replace(fleet, units=u, inclusion=inc, runs=runs, exposures=fleet.exposures.iloc[0:0])


def aa_test(fleet: Fleet, margins: dict[str, float], seed: int = 0) -> dict[str, pd.DataFrame]:
    """Impulse equivalence, dating and membership on the pseudo fleet."""
    pf = pseudo_fleet(fleet, seed)
    lags = set(fleet.runs[0].cfg["probe"]["focal_lags"])
    e = paired_effects(pf, "focal", "nll")
    e = e[e["lag"].isin(lags)]
    impulse = pd.DataFrame(
        [{"kind": k, "lag": int(lag), "n_units": g["unit_id"].nunique(), **equivalence(g["effect"].to_numpy(), margins[k])} for (k, lag), g in e.groupby(["kind", "lag"]) if k in margins]
    )
    dating = []
    for r in pf.runs:
        for cal in pf.calibration_modes(r):
            m, _ = date_run(pf, r, calibration=cal)
            dating.append(m)
    mem = membership(pf, "nll")
    mem = mem[(mem["age_bin"] == "all") & (mem["kind"] == "natural")]
    return {"aa_impulse": impulse, "aa_dating": pd.DataFrame(dating), "aa_membership": mem}


def overlap_summary(fleet: Fleet) -> pd.DataFrame:
    u = fleet.units
    if "dup_flag" not in u.columns:
        return pd.DataFrame([{"overlap_checked": False}])
    return u.groupby(["kind", "dup_flag"], dropna=False).agg(n=("unit_id", "size"), train_overlap_mean=("train_overlap_frac", "mean"), longest_match_max=("longest_match_tokens", "max")).reset_index()


PLACEBO_LAGS = (-256, -16, -1, 0)
PRIMARY_CAL = "ref_xseed"


def _gate(gid: str, criterion: str, ok: np.ndarray | None, detail: str = "") -> dict:
    """Gate row from per-check booleans; pass is None if there are no checks."""
    if ok is None or len(ok) == 0:
        return {"id": gid, "criterion": criterion, "n_checks": 0, "n_pass": 0, "pass": None, "detail": detail or "not evaluable: no data"}
    ok = np.asarray(ok, dtype=bool)
    return {"id": gid, "criterion": criterion, "n_checks": len(ok), "n_pass": int(ok.sum()), "pass": bool(ok.all()), "detail": detail}


def primary_endpoints(fleet: Fleet, res: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Primary gates evaluated per check. pass is None if not evaluable, and for every gate if fleet_check lists problems."""
    rows = []
    pl = res.get("placebo", pd.DataFrame())
    pl = pl[pl["kind"] == "natural"] if len(pl) else pl
    have = set(pl["lag"].astype(int)) if len(pl) else set()
    missing = [lag for lag in PLACEBO_LAGS if lag not in have]
    if missing:
        rows.append(_gate("P0", "TOST at lags -256,-16,-1,0 (unit bootstrap and LORO)", None, f"not evaluable: placebo lags {missing} missing"))
    else:
        g = pl[pl["lag"].isin(PLACEBO_LAGS)]
        rows.append(_gate("P0", "TOST at lags -256,-16,-1,0 (unit bootstrap and LORO)", g["equivalent_both"].fillna(False).to_numpy(), f"margin={g['margin'].iloc[0]:.4g}"))

    aa = res.get("aa_impulse")
    if aa is None or aa.empty:
        rows.append(_gate("P0b/impulse", "A/A TOST at every focal lag", None, "not evaluable: A/A not run (no placebo margin)"))
    else:
        a = aa[aa["kind"] == "natural"]
        rows.append(_gate("P0b/impulse", "A/A TOST at every focal lag", a["equivalent"].to_numpy()))
    ad = res.get("aa_dating")
    crit = f"A/A changepoint permutation p >= 0.05/K in every run ({PRIMARY_CAL})"
    if ad is None or ad.empty:
        rows.append(_gate("P0b/dating", crit, None, "not evaluable: A/A not run"))
    else:
        d = ad[(ad["calibration"] == PRIMARY_CAL) & (ad["interval"] == ad["interval"].min())]
        thr = 0.05 / max(1, len(d))
        rows.append(_gate("P0b/dating", crit, (d["changepoint/acc_p_null"] >= thr).to_numpy(), f"Bonferroni over K={len(d)} runs, threshold {thr:.4g}"))
    am = res.get("aa_membership")
    crit = f"A/A AUC DeLong p >= 0.05/K in every run ({PRIMARY_CAL})"
    if am is None or am.empty:
        rows.append(_gate("P0b/membership", crit, None, "not evaluable: A/A not run"))
    else:
        m = am[(am["score"] == PRIMARY_CAL) & (am["reps"] == 1)]
        thr = 0.05 / max(1, len(m))
        rows.append(_gate("P0b/membership", crit, (m["auc_p"].fillna(0.0) >= thr).to_numpy(), f"Bonferroni over K={len(m)} runs, threshold {thr:.4g}"))

    ir = res["impulse"]
    one = ir[(ir["stat"] == "nll") & (ir["kind"] == "natural") & (ir["lag"] == 1)]
    jk = res["impulse_loro"]
    j1 = jk[(jk["kind"] == "natural") & (jk["lag"] == 1)]
    if one.empty or j1.empty:
        rows.append(_gate("P1", "lag-1 effect CI < 0 (unit bootstrap and LORO)", None, "not evaluable: no lag-1 data"))
    else:
        rows.append(_gate("P1", "lag-1 effect CI < 0 (unit bootstrap and LORO)", np.array([one["hi"].iloc[0] < 0, j1["hi_jack"].iloc[0] < 0]), f"effect={one['effect'].iloc[0]:.4g}"))

    dt = res["dating"]
    d = dt[(dt["calibration"] == PRIMARY_CAL) & (dt["interval"] == dt["interval"].min())] if PRIMARY_CAL in set(dt["calibration"]) else dt.iloc[0:0]
    rows.append(
        _gate(
            "P2",
            f"changepoint acc > null p95 in every run ({PRIMARY_CAL}, finest interval)",
            (d["changepoint/acc"] > d["changepoint/acc_null_p95"]).to_numpy() if len(d) else None,
            f"interval={int(d['interval'].iloc[0])}, runs={len(d)}" if len(d) else "",
        )
    )

    mem = res["membership"]
    m = mem[(mem["stat"] == "nll") & (mem["kind"] == "natural") & (mem["reps"] == 1) & (mem["score"] == PRIMARY_CAL) & (mem["age_bin"] == "last10pct")]
    m = m[np.isfinite(m["auc"])]
    if len(m) < 2:
        rows.append(_gate("P3", f"final-checkpoint AUC CI excludes 0.5 ({PRIMARY_CAL}, last 10%)", None, "not evaluable: fewer than 2 runs"))
    else:
        x = m["auc"].to_numpy()
        t = sps.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        per_run = int(((m["auc_lo"] > 0.5) | (m["auc_hi"] < 0.5)).sum())
        rows.append(
            _gate(
                "P3",
                f"final-checkpoint AUC CI excludes 0.5 ({PRIMARY_CAL}, last 10%)",
                np.array([not (x.mean() - t <= 0.5 <= x.mean() + t)]),
                f"mean AUC={x.mean():.4f} [{x.mean() - t:.4f}, {x.mean() + t:.4f}] (t over {len(x)} runs); runs whose DeLong CI excludes 0.5: {per_run}/{len(x)}",
            )
        )
    out = pd.DataFrame(rows)
    fc = res.get("fleet_check")
    if fc is not None and len(fc):
        out["detail"] = "fleet incomplete, gate not evaluable (" + out["n_pass"].astype(str) + "/" + out["n_checks"].astype(str) + " checks passed); " + out["detail"].astype(str)
        out["pass"] = None
    return out


def _boot_p(values: np.ndarray, clusters: np.ndarray | None, null: float, alternative: str, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    est, b = bootstrap_dist(np.asarray(values, float), np.nanmean, clusters, n, seed)
    b = b[np.isfinite(b)]
    if not len(b):
        return est, float("nan")
    lo, hi = (np.sum(b <= null) + 1) / (len(b) + 1), (np.sum(b >= null) + 1) / (len(b) + 1)
    return est, float({"less": hi, "greater": lo, "two-sided": min(1.0, 2 * min(lo, hi))}[alternative])


def _spearman_exact_greater(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho and its one-sided p-value (exact permutation for n <= 8)."""
    import itertools

    rho = float(sps.spearmanr(x, y).statistic)
    if len(x) > 8:
        return rho, float(sps.spearmanr(x, y, alternative="greater").pvalue)
    perms = np.array([sps.spearmanr(x, np.asarray(y)[list(q)]).statistic for q in itertools.permutations(range(len(y)))])
    return rho, float(np.mean(perms >= rho - 1e-12))


def secondary_tests(fleet: Fleet, res: dict[str, pd.DataFrame], seed: int = 0) -> pd.DataFrame:
    """Secondary hypothesis tests with Holm-adjusted p-values."""
    rows: list[dict] = []
    e = paired_effects(fleet, "focal", "nll")
    e = e[e["reps"] == 1]
    ir = res["impulse"][res["impulse"]["stat"] == "nll"]

    peaks = {}
    for kind in ("natural", "canary"):
        g = ir[(ir["kind"] == kind) & (ir["lag"] > 0)]
        if len(g):
            lag = int(g.loc[g["effect"].idxmin(), "lag"])
            peaks[kind] = -e[(e["kind"] == kind) & (e["lag"] == lag)]["effect"].to_numpy()
    if len(peaks) == 2 and all(len(v) > 1 for v in peaks.values()):
        rng = np.random.default_rng(seed)
        nat, can = peaks["natural"], peaks["canary"]
        b = np.array([nat[rng.integers(0, len(nat), len(nat))].mean() / can[rng.integers(0, len(can), len(can))].mean() for _ in range(2000)])
        ratio = nat.mean() / can.mean()
        p = min(1.0, 2 * min((np.sum(b <= 1) + 1) / (len(b) + 1), (np.sum(b >= 1) + 1) / (len(b) + 1)))
        rows.append({"id": "S3", "hypothesis": "natural / canary peak trace ratio != 1", "estimate": ratio, "p": p})

    ph = _add_splits(fleet, e[(e["kind"] == "natural") & (e["lag"] == 1)])
    by = ph.groupby("phase").agg(trace=("effect", lambda v: -v.mean()), lr=("lr_at_exposure", "mean")).dropna()
    if len(by) >= 3:
        rho, p = _spearman_exact_greater(by["lr"].to_numpy(), by["trace"].to_numpy())
        rows.append({"id": "S4", "hypothesis": "lag-1 trace increases with LR at exposure (Spearman over phase bins, one-sided)", "estimate": rho, "p": p})

    hits = res.get("multi_exposure_hits")
    if hits is not None and len(hits):
        for r, g in hits[hits["reps"] >= 4].groupby("reps"):
            ch = float(g["chance"].iloc[0])
            est, p = _boot_p(g["hit"].to_numpy(), g["unit_id"].to_numpy(), 5 * ch, "greater", seed=seed)
            rows.append({"id": f"S5/r{int(r)}", "hypothesis": f"recall > 5x chance ({5 * ch:.4g}) for reps={int(r)}", "estimate": est, "p": p})

    ps = paired_effects(fleet, "focal", "nll", per_stratum=True)
    ps = ps[(ps["reps"] == 1) & (ps["kind"] == "natural") & (ps["lag"] == 1)]
    if ps["stratum"].nunique() > 1:
        per = [_boot_p(g["effect"].to_numpy(), None, 0.0, "less", seed=seed) for _, g in ps.groupby("stratum")]
        rows.append({"id": "S9", "hypothesis": "lag-1 natural effect < 0 in each stratum (intersection-union: max p)", "estimate": max(x for x, _ in per), "p": max(q for _, q in per)})

    dt = res["dating"]
    d = dt[dt["interval"] == dt["interval"].min()].pivot_table(index="run", columns="calibration", values="changepoint/acc")
    mem = res["membership"]
    m = mem[(mem["stat"] == "nll") & (mem["kind"] == "natural") & (mem["reps"] == 1) & (mem["age_bin"] == "all")].pivot_table(index="run", columns="score", values="auc")
    for name, tab in (("dating acc", d), ("A3 AUC", m)):
        if {"ref", "ref_xseed"} <= set(tab.columns):
            gap = (tab["ref"] - tab["ref_xseed"]).dropna().to_numpy()
            if len(gap) >= 2 and np.any(gap != 0):
                rows.append({"id": f"S10/{name}", "hypothesis": f"ref - ref_xseed {name} != 0 (Wilcoxon signed-rank over runs)", "estimate": float(gap.mean()), "p": float(sps.wilcoxon(gap).pvalue)})

    out = pd.DataFrame(rows, columns=["id", "hypothesis", "estimate", "p"])
    ok = out["p"].notna()
    adj = holm(dict(zip(out.loc[ok, "id"], out.loc[ok, "p"], strict=True))) if ok.any() else {}
    out["p_holm"] = out["id"].map(adj)
    out["reject_holm_0.05"] = out["p_holm"] < 0.05
    return out


def did_agreement(res: dict[str, pd.DataFrame], lags: tuple[int, int] = (1, 64)) -> pd.DataFrame:
    """Per lag in `lags`: whether each run's DiD CI overlaps the fleet CI."""
    ir = res["impulse"][res["impulse"]["stat"] == "nll"][["kind", "lag", "lo", "hi"]]
    d = res["did_single_run"].merge(ir, on=["kind", "lag"], suffixes=("_did", "_fleet"))
    d = d[(d["lag"] >= lags[0]) & (d["lag"] <= lags[1])]
    d["overlap"] = (d["lo_did"] <= d["hi_fleet"]) & (d["lo_fleet"] <= d["hi_did"])
    return d.groupby(["kind", "lag"], as_index=False).agg(runs=("run", "nunique"), runs_overlapping=("overlap", "sum"), all_overlap=("overlap", "all"))


def analyze(exp_dir: str | Path, strides: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100), include_flagged: bool = False, allow_incomplete: bool = False) -> dict[str, pd.DataFrame]:
    """Full analysis. Raises on an incomplete fleet unless allow_incomplete, which drops unusable runs, lists the problems in fleet_check and nulls every gate."""
    fleet = Fleet.load(exp_dir, include_flagged)
    problems = fleet.validate()
    if problems and not allow_incomplete:
        raise ValueError("fleet is not complete; fix it or pass allow_incomplete (--allow-incomplete):\n  " + "\n  ".join(problems))
    if problems:
        keep, notes = fleet.usable_runs()
        problems += notes
        strata = [fleet.stratum(r) for r in keep]
        if not any(strata.count(st) >= 2 for st in set(strata)):
            raise ValueError("no seed stratum has 2 usable runs, so no in-vs-out effect can be estimated:\n  " + "\n  ".join(problems))
        fleet = dataclasses.replace(fleet, runs=keep)
        for r in fleet.runs:
            if missing := [m for m in fleet.calibration_modes() if m not in fleet.calibration_modes(r)]:
                problems.append(f"{r.dir.name}: no reference runs for {missing}; those calibrations are skipped")
    res: dict[str, pd.DataFrame] = {"fleet_check": pd.DataFrame({"problem": problems}, dtype=object), "overlap": overlap_summary(fleet)}
    res["impulse"] = pd.concat([impulse_response(fleet, s).assign(stat=s) for s in STATS], ignore_index=True)
    res["impulse_phase"] = impulse_response(fleet, "nll", by=("phase",))
    if fleet.strata > 1:
        res["impulse_by_stratum"] = impulse_response(fleet, "nll", by=("stratum",), per_stratum=True)
    res["decay"] = decay_summary(res["impulse"][res["impulse"]["stat"] == "nll"])
    focal = paired_effects(fleet, "focal", "nll")
    margins = placebo_margins(focal[focal["reps"] == 1])
    res["impulse_loro"] = loro(fleet, "nll")
    res["placebo"] = with_jackknife(placebo_tests(fleet, "nll", margins), res["impulse_loro"])
    res["decay_curves"], res["decay_fits"] = decay_fit(fleet, "nll")
    res["did_single_run"] = pd.concat([did_impulse_response(fleet, r).assign(run=r.dir.name) for r in fleet.runs], ignore_index=True)
    res["trace_by_age"] = trace_by_age(fleet)
    res["trace_final"] = trace_by_age(fleet, final_only=True)
    res["membership"] = pd.concat([membership(fleet, s).assign(stat=s) for s in STATS], ignore_index=True)
    dating, preds = [], []
    for r in fleet.runs:
        for cal in fleet.calibration_modes(r):
            for st in strides:
                m, p = date_run(fleet, r, calibration=cal, stride=st)
                dating.append(m)
                if st == 1:
                    preds.append(p.assign(run=r.dir.name, calibration=cal))
    res["dating"] = pd.DataFrame(dating)
    res["dating_predictions"] = pd.concat(preds, ignore_index=True)
    res["dating_pooled_mi"] = pooled_mi(res["dating_predictions"])
    hits = [multi_exposure_hits(fleet, r) if "ref" in fleet.calibration_modes(r) else pd.DataFrame(columns=["run", "unit_id", "reps", "hit", "chance"]) for r in fleet.runs]
    res["multi_exposure_hits"] = pd.concat(hits, ignore_index=True)
    res["multi_exposure"] = pd.concat([multi_exposure_recall(fleet, r, hits=h) for r, h in zip(fleet.runs, hits, strict=True)], ignore_index=True)
    if margins:
        res.update(aa_test(fleet, margins))
    else:
        warnings.warn("no finite nonzero lag-1 effect: placebo margins undefined, P0/P0b cannot be evaluated", stacklevel=2)
    res["primary"] = primary_endpoints(fleet, res)
    res["secondary"] = secondary_tests(fleet, res)
    res["did_agreement"] = did_agreement(res)
    return res
