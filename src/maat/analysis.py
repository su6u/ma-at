"""Fleet analysis. Sign convention: effect = loss(in) - loss(out); a trace is a negative effect.

Interval i of a grid spans (g_i, g_{i+1}]; an exposure at step t falls in interval i iff g_i <= t < g_{i+1}.

Causal effects are formed inside each seed stratum (runs sharing init and data order) and then
averaged over strata. Reference calibration comes in two flavours:
  ref        out-runs of the target's own stratum (same trajectory: an upper bound on an auditor)
  ref_xseed  out-runs of the other strata (different init and data order: a realistic auditor)
"""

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
from .stats import auc, equivalence, mean_ci, mutual_information_bits, permutation_null, tpr_at_fpr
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
        """Units flagged as near-duplicates of training text (schedule/overlap.parquet) are moved to
        group "flagged" and drop out of every analysis unless include_flagged is set."""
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

    def refs(self, run: Run, mode: str) -> list[Run]:
        if mode == "ref":
            return [o for o in self.runs if o is not run and self.stratum(o) == self.stratum(run)]
        if mode == "ref_xseed":
            return [o for o in self.runs if self.stratum(o) != self.stratum(run)]
        raise ValueError(mode)

    def ref_mean(self, run: Run, mode: str, stat: str, table: str, cols: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Per-unit mean over reference runs that excluded the unit; NaN where no such run exists."""
        others = self.refs(run, mode)
        if not others:
            raise ValueError(f"no {mode} reference runs for {run.dir.name}")
        stack = np.stack([np.where(self.inclusion[o.row][:, None], np.nan, self.grid(o, stat, table)[1][:, cols]) for o in others])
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

    def mask(self, kind: str = "natural", reps: int | None = 1, group: str = "fleet") -> np.ndarray:
        u = self.units
        m = u["kind"].eq(kind).to_numpy() & u["group"].eq(group).to_numpy()
        return m & u["reps"].eq(reps).to_numpy() if reps is not None else m

    def calibration_modes(self) -> tuple[str, ...]:
        return ("raw", "pop", "ref", "ref_xseed") if self.strata > 1 else ("raw", "pop", "ref")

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
    """Per (unit, step) causal effect: in-runs minus out-runs within each stratum, then averaged over strata."""
    strata = np.array([fleet.stratum(r) for r in fleet.runs])
    fleet_units = fleet.units["group"].eq("fleet").to_numpy()
    if table == "grid":
        steps, stack = None, []
        for r in fleet.runs:
            steps, arr = fleet.grid(r, stat)
            stack.append(arr)
        X = np.stack(stack).astype(np.float64)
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
    """Effect vs lag after a single exposure. Lags <= 0 evaluate weights before the update: placebos that must be ~0."""
    e = paired_effects(fleet, "focal", stat, per_stratum=per_stratum)
    e = e[e["reps"] == 1]
    e = _add_splits(fleet, e)
    return _summ(e, ["kind", *by, "lag"])


def placebo_tests(fleet: Fleet, stat: str = "nll", margins: dict[str, float] | None = None) -> pd.DataFrame:
    """TOST equivalence at every lag <= 0. Margin: PLACEBO_MARGIN x |effect at lag 1| per kind (pre-registered)."""
    e = paired_effects(fleet, "focal", stat)
    e = e[e["reps"] == 1]
    margins = margins or placebo_margins(e)
    rows = []
    for (kind, lag), g in e[e["lag"] <= 0].groupby(["kind", "lag"]):
        if kind in margins:
            rows.append({"kind": kind, "lag": int(lag), "n_units": g["unit_id"].nunique(), **equivalence(g["effect"].to_numpy(), margins[kind])})
    return pd.DataFrame(rows)


def with_jackknife(placebo: pd.DataFrame, jack: pd.DataFrame) -> pd.DataFrame:
    """Placebos must pass TOST with both the unit bootstrap and the leave-one-run-out interval."""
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
    """Leave-one-run-out jackknife of the impulse response: captures run-level noise that a
    bootstrap over units ignores. Var_J = (K-1)/K * sum_k (theta_-k - theta_bar)^2, t_{K-1} interval."""
    full = _lag_means(fleet, stat)
    drops = []
    for r in fleet.runs:
        sub = dataclasses.replace(fleet, runs=[o for o in fleet.runs if o is not r])
        drops.append(_lag_means(sub, stat).reindex(full.index))
    D = np.stack([d.to_numpy() for d in drops])
    K = D.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        se = np.sqrt((K - 1) / K * np.nansum((D - np.nanmean(D, 0)) ** 2, 0))
    t = sps.t.ppf(1 - alpha / 2, K - 1)
    t90 = sps.t.ppf(0.95, K - 1)
    out = full.rename("effect").reset_index()
    out["se_jack"] = se
    out["lo_jack"], out["hi_jack"] = out["effect"] - t * se, out["effect"] + t * se
    out["lo90_jack"], out["hi90_jack"] = out["effect"] - t90 * se, out["effect"] + t90 * se
    out["n_runs"] = K
    return out


def did_impulse_response(fleet: Fleet, run: Run, stat: str = "nll") -> pd.DataFrame:
    """Single-run estimate: difference-in-differences against each unit's held-out partner,
    contrasted between randomly included and excluded units. No fleet required."""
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
    """Grid-resolution decay over the whole run; age = steps since the last exposure."""
    e = paired_effects(fleet, "grid", stat)
    e = e[e["age"] > 0]
    if final_only:
        e = e[e["step"] == e["step"].max()]
    e = _add_splits(fleet, e)
    e["age_bin"] = pd.cut(e["age"], AGE_BINS, right=True)
    return _summ(e, ["kind", "reps", "age_bin"])


def decay_summary(ir: pd.DataFrame) -> pd.DataFrame:
    """Peak trace, lag of peak, half-life (log-interpolated) and residual at the largest lag."""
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
                "placebo_lag0": -tr[lags == 0][0] if (lags == 0).any() else np.nan,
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


def _fit(model: str, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    from scipy.optimize import curve_fit

    f, names = DECAY_MODELS[model]
    lo = {"exp_plateau": [-np.inf, 1e-3, -np.inf], "power": [-np.inf, 1e-3, 0.0], "two_exp": [-np.inf, 1e-3, -np.inf, 1e-3]}[model]
    bounds = (lo, [np.inf] * len(names))
    try:
        p, _ = curve_fit(f, x, y, p0=_p0(x, y, model), sigma=1 / np.sqrt(np.maximum(w, 1e-9)), bounds=bounds, maxfev=20000)
        return p
    except (RuntimeError, ValueError):
        return None


def _half_life(model: str, p: np.ndarray, x_first: float, horizon: float) -> float:
    """Time after the first post-exposure point at which the fitted trace falls to half its value there."""
    f = DECAY_MODELS[model][0]
    xs = x_first + np.geomspace(1e-3, horizon * 100, 4000)
    v0, v = f(x_first, *p), f(xs, *p)
    hit = np.flatnonzero(v <= v0 / 2)
    return float(xs[hit[0]] - x_first) if len(hit) and v0 > 0 else float("inf")


def decay_fit(fleet: Fleet, stat: str = "nll", n_boot: int = 200, n_lr_bins: int = 16, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parametric decay of the single-exposure trace on a balanced cohort (units exposed early enough
    that every post-exposure lag is observed), against two time axes:
      steps   lag in optimizer steps
      lr_eq   cumulative learning rate after the exposure update, in peak-LR steps
    Fits exp+plateau, power law and two-timescale exponential to bin means; CIs bootstrap units.
    Returns (curves, fits)."""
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
                bp = [q for b in boots if (q := _fit(model, b[0], b[1], b[2])) is not None]
                bh = [_half_life(model, q, b[0][0], horizon) for q, b in zip(bp, boots, strict=False)]
                rec = {"kind": kind, "axis": axis, "model": model, "aic": aic, "half_life": _half_life(model, p, xm[0], horizon), "n_boot_ok": len(bp), "cohort_units": len(units)}
                rec["half_life_lo"], rec["half_life_hi"] = np.nanquantile(bh, [0.025, 0.975]) if bh else (np.nan, np.nan)
                for j, name in enumerate(names):
                    rec[name] = p[j]
                    if bp:
                        rec[f"{name}_lo"], rec[f"{name}_hi"] = np.nanquantile([q[j] for q in bp], [0.025, 0.975])
                fits.append(rec)
    fits = pd.DataFrame(fits)
    if len(fits):
        fits["delta_aic"] = fits["aic"] - fits.groupby(["kind", "axis"])["aic"].transform("min")
    return pd.concat(curves, ignore_index=True), fits


def membership(fleet: Fleet, stat: str = "nll", step: int | None = None) -> pd.DataFrame:
    """Single-checkpoint membership per target run, by age bin. Scores: raw loss; same-stratum
    out-reference calibration (ref, and lira = ref / pooled sigma); cross-stratum (ref_xseed)."""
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
            age = at - u["last_step"].to_numpy()
            reps = u["reps"].to_numpy()
            bins = pd.cut(age, AGE_BINS).astype(str)
            for name, s in scores.items():
                okn = neg & np.isfinite(s)
                for rep in np.unique(reps[seen]):
                    sel = seen & (reps == rep) & np.isfinite(s)
                    groups = [("all", sel)] + [(b, sel & (bins == b)) for b in np.unique(bins[sel])]
                    for b, m in groups:
                        rec = {"run": r.dir.name, "stratum": fleet.stratum(r), "kind": kind, "reps": rep, "age_bin": b, "score": name, "step": int(at)}
                        rec.update({"n_pos": int(m.sum()), "n_neg": int(okn.sum()), "auc": auc(s[m], s[okn])})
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
    """Plug-in MI minus its mean under a permutation null, which removes the small-sample bias
    (large when intervals outnumber members). With `units`, true labels are permuted at the unit
    level so repeated observations of one unit stay tied."""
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
    """Primary "bits recovered" metric: permutation-corrected MI after merging intervals into ~n/per_bin
    equal-width bins. At ~1 member per interval the plug-in MI saturates near log2(n) for any predictor,
    so the fine-resolution corrected value is ~0 even for a perfect dater and is only a diagnostic."""
    g = int(np.clip(len(np.unique(units)) if units is not None else len(pred), 2 * per_bin, None) // per_bin)
    g = min(g, n_intervals)
    edges = np.linspace(0, n_intervals, g + 1)[1:-1]
    m = mi_corrected(np.digitize(pred, edges), np.digitize(true, edges), units, seed=seed)
    return {"coarse_bins": g, "mi_coarse": m["mi_corrected"], "mi_coarse_frac": m["mi_corrected"] / np.log2(g)}


def dating_table(run: Run) -> str:
    return "panel" if len(run.table("panel")) else "grid"


def date_run(fleet: Fleet, run: Run, stat: str = "nll", calibration: str = "ref", stride: int = 1, kind: str = "natural", J: int = 6, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Blind dating from a grid of checkpoints. Returns metrics and per-unit predictions.

    calibration: raw | pop (subtract heldout median per checkpoint) | ref (same-stratum out-runs)
    | ref_xseed (out-runs from other seed strata).
    """
    table = dating_table(run)
    steps, L = fleet.grid(run, stat, table)
    keep = np.arange(0, len(steps), stride)
    if keep[-1] != len(steps) - 1:
        keep = np.append(keep, len(steps) - 1)
    steps, L = steps[keep], L[:, keep].astype(np.float64)
    u = fleet.units
    held = u["group"].eq("heldout").to_numpy() & u["kind"].eq(kind).to_numpy()
    if calibration == "pop":
        L = L - np.nanmedian(L[held & np.isfinite(L).all(1)], 0)
    elif calibration in ("ref", "ref_xseed"):
        L = L - fleet.ref_mean(run, calibration, stat, table, cols=keep)
    has = np.isfinite(L).all(1)
    held &= has
    D = np.diff(L, axis=1)
    Z = _robust_z(D, held)

    incl = fleet.inclusion[run.row]
    mem = fleet.mask(kind, 1) & incl & has
    non = ((fleet.mask(kind, None) & ~incl) | held) & has
    true_i = _intervals(steps, u["first_step"].to_numpy())
    n_int = D.shape[1]

    rng = np.random.default_rng(seed)
    mem_idx = np.flatnonzero(mem)
    fold = rng.integers(0, 2, size=len(mem_idx))
    pred_cp = np.nanargmin(np.where(np.isnan(Z), np.inf, Z), axis=1)
    score_cp = -np.nanmin(np.where(np.isnan(Z), np.inf, Z), axis=1)
    pred_mf = np.zeros(len(u), dtype=np.int64)
    score_mf = np.zeros(len(u))
    for f in (0, 1):
        h = _template(Z[mem_idx[fold != f]], true_i[mem_idx[fold != f]], J)
        S = _filter(Z, h)
        tgt = np.concatenate([mem_idx[fold == f], np.flatnonzero(non)]) if f == 0 else mem_idx[fold == f]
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
            pd.DataFrame(
                {"unit_id": np.flatnonzero(mem), "method": name, "true_step": u["first_step"].to_numpy()[mem], "true_interval": t, "pred_interval": p, "score": score[mem], "n_intervals": n_int}
            )
        )
    return out, pd.concat(preds, ignore_index=True)


def pooled_mi(preds: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Permutation-corrected MI over all target runs' predictions, permuting at the unit level."""
    rows = []
    for (cal, method), g in preds.groupby(["calibration", "method"]):
        p, t, units = g["pred_interval"].to_numpy(), g["true_interval"].to_numpy(), g["unit_id"].to_numpy()
        mi = {**mi_corrected(p, t, units=units, seed=seed), **mi_coarse(p, t, int(g["n_intervals"].iloc[0]), units=units, seed=seed)}
        rows.append({"calibration": cal, "method": method, "n_obs": len(g), "n_units": g["unit_id"].nunique(), **mi})
    return pd.DataFrame(rows)


def multi_exposure_recall(fleet: Fleet, run: Run, stat: str = "nll", calibration: str = "ref") -> pd.DataFrame:
    """For units with r exposures: fraction of true exposure intervals among the r most negative drops."""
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
        ids = np.flatnonzero(fleet.mask("natural", r) & incl)
        hits = []
        for uid in ids:
            true = set(_intervals(steps, ex.loc[ex["unit_id"] == uid, "step"].to_numpy()).tolist())
            top = np.argsort(np.nan_to_num(Z[uid], nan=np.inf))[: len(true)]
            hits.append(len(true & set(top.tolist())) / len(true))
        est, lo, hi = mean_ci(np.array(hits))
        rows.append({"run": run.dir.name, "reps": int(r), "recall": est, "lo": lo, "hi": hi, "chance": r / Z.shape[1], "n": len(ids)})
    return pd.DataFrame(rows)


def pseudo_fleet(fleet: Fleet, seed: int = 0) -> Fleet:
    """A/A fleet: half of the heldout units (never trained in any run) get a pseudo exposure step and
    balanced pseudo-inclusion; the other half stay heldout; real fleet units are dropped. A heldout unit
    that is some focal unit's partner takes that unit's exposure step, so its focal observations line up
    with the pseudo exposure. Every downstream metric must come out at chance."""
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
    """Run the pipeline on a pseudo fleet; effects must be equivalent to zero and dating at chance."""
    pf = pseudo_fleet(fleet, seed)
    lags = set(fleet.runs[0].cfg["probe"]["focal_lags"])
    e = paired_effects(pf, "focal", "nll")
    e = e[e["lag"].isin(lags)]
    impulse = pd.DataFrame(
        [{"kind": k, "lag": int(lag), "n_units": g["unit_id"].nunique(), **equivalence(g["effect"].to_numpy(), margins[k])} for (k, lag), g in e.groupby(["kind", "lag"]) if k in margins]
    )
    dating = []
    for r in pf.runs:
        for cal in pf.calibration_modes():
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


def analyze(exp_dir: str | Path, strides: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100), include_flagged: bool = False) -> dict[str, pd.DataFrame]:
    fleet = Fleet.load(exp_dir, include_flagged)
    res: dict[str, pd.DataFrame] = {"overlap": overlap_summary(fleet)}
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
        for cal in fleet.calibration_modes():
            for st in strides:
                m, p = date_run(fleet, r, calibration=cal, stride=st)
                dating.append(m)
                if st == 1:
                    preds.append(p.assign(run=r.dir.name, calibration=cal))
    res["dating"] = pd.DataFrame(dating)
    res["dating_predictions"] = pd.concat(preds, ignore_index=True)
    res["dating_pooled_mi"] = pooled_mi(res["dating_predictions"])
    res["multi_exposure"] = pd.concat([multi_exposure_recall(fleet, r) for r in fleet.runs], ignore_index=True)
    if margins:
        res.update(aa_test(fleet, margins))
    return res
