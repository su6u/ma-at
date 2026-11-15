from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KIND_COLOR = {"natural": "#1f77b4", "canary": "#d62728"}


def _md(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    cols = list(df.columns)
    fmt = [[floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row] for row in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in fmt])


def _lagx(ax) -> None:
    ax.set_xscale("symlog", linthresh=1)
    ax.axhline(0, color="k", lw=0.6)
    ax.grid(alpha=0.3)


def fig_impulse(ir: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in zip(axes, ("natural", "canary"), strict=True):
        g = ir[(ir["kind"] == kind) & (ir["stat"] == "nll")].sort_values("lag")
        if g.empty:
            continue
        ax.plot(g["lag"], -g["effect"], "o-", color=KIND_COLOR[kind])
        ax.fill_between(g["lag"], -g["hi"], -g["lo"], color=KIND_COLOR[kind], alpha=0.25)
        _lagx(ax)
        ax.set(title=f"{kind}: exposure trace (single exposure)", xlabel="steps since exposure (0 = placebo, pre-update)", ylabel="loss(out) - loss(in)  [nats]")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_phase(irp: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    g = irp[irp["kind"] == "natural"]
    for i, (phase, h) in enumerate(sorted(g.groupby("phase"), key=lambda t: t[0])):
        h = h.sort_values("lag")
        ax.plot(h["lag"], -h["effect"], "o-", ms=3, color=plt.cm.viridis(i / max(1, g["phase"].nunique() - 1)), label=f"exposed at {phase} of training")
    _lagx(ax)
    ax.set(xlabel="steps since exposure", ylabel="trace [nats]", title="natural docs: trace by training phase")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_age(tba: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (kind, reps), g in tba.groupby(["kind", "reps"]):
        x = np.arange(len(g))
        ax.errorbar(x, -g["effect"], yerr=[g["effect"] - g["lo"], g["hi"] - g["effect"]], fmt="o-", ms=3, capsize=2, label=f"{kind} r={reps}")
        ax.set_xticks(x, g["age_bin"].astype(str), rotation=45, fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel="steps since last exposure", ylabel="trace [nats]", title=title)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_dating(dating: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, method in zip(axes, ("changepoint", "matched"), strict=True):
        for cal, g in dating.groupby("calibration"):
            a = g.groupby("interval")[[f"{method}/acc", "chance_exact", f"{method}/acc_null_p95"]].mean().reset_index()
            ax.plot(a["interval"], a[f"{method}/acc"], "o-", label=f"{cal}")
        ax.plot(a["interval"], a["chance_exact"], "k--", lw=0.8, label="chance")
        ax.plot(a["interval"], a[f"{method}/acc_null_p95"], "k:", lw=0.8, label="permutation null p95")
        ax.set(xscale="log", yscale="log", xlabel="checkpoint interval [steps]", ylabel="exact-interval accuracy", title=f"dating once-seen natural docs ({method})")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(res: dict[str, pd.DataFrame], out: Path, title: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for k, df in res.items():
        df.assign(**{c: df[c].astype(str) for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)}).to_parquet(out / f"{k}.parquet")
    fig_impulse(res["impulse"], out / "impulse.png")
    fig_phase(res["impulse_phase"], out / "impulse_phase.png")
    fig_age(res["trace_by_age"], out / "trace_by_age.png", "trace vs age, all checkpoints")
    fig_age(res["trace_final"], out / "trace_final.png", "trace at the final checkpoint (recency)")
    fig_dating(res["dating"], out / "dating.png")

    mem = res["membership"]
    mem_all = mem[(mem["age_bin"] == "all") & (mem["stat"] == "nll")].groupby(["kind", "reps", "score"])[["auc", "tpr@0.01", "tpr@0.001"]].agg(["mean", "std"])
    mem_all.columns = [f"{a}_{b}" for a, b in mem_all.columns]
    d1 = res["dating"][res["dating"]["interval"] == res["dating"]["interval"].min()]
    dcols = [c for c in d1.columns if c.startswith(("changepoint/", "matched/")) and not c.endswith(("_lo", "_hi"))]
    dsum = d1.groupby("calibration")[dcols + ["chance_exact"]].mean().reset_index()
    ir = res["impulse"][res["impulse"]["stat"] == "nll"][["kind", "lag", "effect", "lo", "hi", "d_prime", "n_units"]]
    d1x = d1[d1["calibration"] == "ref_xseed"] if "ref_xseed" in set(d1["calibration"]) else d1
    p2 = d1x[["run", "stratum", "calibration", "interval", "n_members", "changepoint/acc", "changepoint/acc_lo", "changepoint/acc_hi", "changepoint/acc_null_p95"]]
    p3 = mem[(mem["stat"] == "nll") & (mem["kind"] == "natural") & (mem["reps"] == 1) & (mem["score"] == "ref_xseed") & (mem["age_bin"].isin(["all", "last10pct"]))]
    p3 = p3[["run", "age_bin", "n_pos", "n_neg", "auc", "auc_lo", "auc_hi", "tpr@0.01"]].sort_values(["age_bin", "run"])

    md = [
        f"# {title}",
        "",
        "Effects are loss(in) - loss(out) in nats; negative = trace. CIs are 95% bootstrap over units.",
        "",
        "## Fleet completeness",
        ("**INCOMPLETE FLEET: primary gates are not evaluable.**\n\n" + _md(res["fleet_check"]))
        if len(res.get("fleet_check", []))
        else "complete: every inclusion row has one finished run; background digests agree within strata",
        "",
        "## Primary endpoints (each check counted separately; pass = None means not evaluable, which is a failure)",
        _md(res["primary"]) if "primary" in res else "n/a",
        "",
        "## Secondary endpoints (Holm-corrected family)",
        _md(res["secondary"]) if "secondary" in res and len(res["secondary"]) else "n/a",
        "",
        "## S6: single-run DiD CI overlaps the fleet CI (lags 1-64)",
        _md(res["did_agreement"]) if "did_agreement" in res and len(res["did_agreement"]) else "n/a",
        "",
        "## Near-duplicate check",
        _md(res["overlap"]) if "overlap" in res else "n/a",
        "",
        "## Decay summary (nll)",
        _md(res["decay"]),
        "",
        "## Impulse response",
        "![](impulse.png)",
        "",
        _md(ir),
        "",
        "![](impulse_phase.png)",
        "",
        "## Decay fits (balanced cohort; half-life to 50% of the first post-exposure trace)",
        _md(
            res["decay_fits"][
                [c for c in ("kind", "axis", "model", "delta_aic", "delta_aic_obs", "half_life", "half_life_lo", "half_life_hi", "c", "k", "cohort_units") if c in res["decay_fits"].columns]
            ]
        )
        if "decay_fits" in res and len(res["decay_fits"])
        else "n/a",
        "",
        "## Run-level uncertainty: leave-one-run-out jackknife vs unit bootstrap",
        _md(res["impulse_loro"].merge(res["impulse"][res["impulse"]["stat"] == "nll"][["kind", "lag", "lo", "hi"]], on=["kind", "lag"])) if "impulse_loro" in res else "n/a",
        "",
        "## Placebos: TOST equivalence at lags <= 0 (margin = 10% of |lag-1 effect|), unit bootstrap and leave-one-run-out",
        _md(res["placebo"]) if "placebo" in res else "n/a",
        "",
        "## Replication across seed strata",
        _md(res["impulse_by_stratum"][["kind", "stratum", "lag", "effect", "lo", "hi", "n_units"]]) if "impulse_by_stratum" in res else "single stratum",
        "",
        "## Single-run DiD replication (mean over runs)",
        _md(res["did_single_run"].groupby(["kind", "lag"], as_index=False)[["effect", "lo", "hi"]].mean()),
        "",
        "## Trace vs age",
        "![](trace_by_age.png) ![](trace_final.png)",
        "",
        "## Membership at the final checkpoint (mean/std over target runs)",
        _md(mem_all.reset_index()),
        "",
        "## Dating at the finest checkpoint interval (mean over target runs)",
        "![](dating.png)",
        "",
        _md(dsum),
        "",
        "### P2 per run (finest interval)",
        _md(p2),
        "",
        "### P3 per run (final checkpoint, ref_xseed, DeLong 95% CI)",
        _md(p3) if len(p3) else "n/a",
        "",
        "## Bits of order recovered (permutation-corrected MI, pooled over runs, finest interval)",
        _md(res["dating_pooled_mi"]),
        "",
        "## A/A test (pseudo-exposed heldout units; everything must be null)",
        _md(res["aa_impulse"]) if "aa_impulse" in res else "n/a",
        "",
        _md(res["aa_dating"][["run", "calibration"] + [c for c in res["aa_dating"].columns if c.endswith(("/acc", "/acc_null_p95", "/mi_corrected", "/detect_auc"))]]) if "aa_dating" in res else "",
        "",
        _md(res["aa_membership"][["run", "score", "n_pos", "n_neg", "auc", "auc_lo", "auc_hi", "tpr@0.01"]]) if "aa_membership" in res else "",
        "",
        "## Multi-exposure recall",
        _md(res["multi_exposure"].groupby("reps")[["recall", "chance"]].mean().reset_index()),
    ]
    path = out / "report.md"
    path.write_text("\n".join(md))
    return path


def log_to_wandb(res: dict[str, pd.DataFrame], out: Path, experiment: str, project: str = "maat", entity: str | None = None) -> None:
    import wandb

    run = wandb.init(project=project, entity=entity, name=f"{experiment}/analysis", group=experiment, job_type="analysis", dir=str(out))
    for png in out.glob("*.png"):
        run.log({f"fig/{png.stem}": wandb.Image(str(png))})
    for k, df in res.items():
        if len(df) <= 20000:
            run.log({f"table/{k}": wandb.Table(dataframe=df.assign(**{c: df[c].astype(str) for c in df.columns if df[c].dtype == object or isinstance(df[c].dtype, pd.CategoricalDtype)}))})
    run.summary.update(json.loads(res["decay"].to_json(orient="index")))
    art = wandb.Artifact(f"{experiment}-analysis", type="analysis")
    art.add_dir(str(out))
    run.log_artifact(art)
    run.finish()
