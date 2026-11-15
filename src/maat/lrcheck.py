"""LR sweep report: keep the preset LR unless another reaches a final val loss more than TOL lower without spikes or non-finite loss."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TOL = 0.01


def _run_record(rd: Path) -> dict:
    cfg = json.loads((rd / "config.json").read_text())
    rows = [json.loads(ln) for ln in (rd / "scalars.jsonl").read_text().splitlines() if ln] if (rd / "scalars.jsonl").exists() else []
    val = [(r["step"], r["val/loss"]) for r in rows if "val/loss" in r]
    events = [json.loads(ln) for ln in (rd / "events.jsonl").read_text().splitlines() if ln] if (rd / "events.jsonl").exists() else []
    status = json.loads((rd / "summary.json").read_text()).get("status") if (rd / "summary.json").exists() else "missing"
    return {
        "experiment": cfg["experiment"],
        "run": rd.name,
        "lr": cfg["optim"]["lr"],
        "status": status,
        "final_val": val[-1][1] if val else float("nan"),
        "min_val": min(v for _, v in val) if val else float("nan"),
        "spikes": sum(e["kind"] == "spike" for e in events),
        "nonfinite": sum(e["kind"] == "nonfinite" for e in events),
    }


def lr_report(exp_dirs: list[str]) -> pd.DataFrame:
    from .experiments import LR

    recs = [_run_record(rd) for d in exp_dirs for rd in sorted(Path(d).glob("r[0-9][0-9]")) if (rd / "config.json").exists()]
    df = pd.DataFrame(recs)
    out = []
    for exp, g in df.groupby("experiment"):
        size = exp.rsplit("-", 1)[-1]
        preset = LR[size]
        ok = g[(g["spikes"] == 0) & (g["nonfinite"] == 0) & (g["status"] == "done")]
        base = g[(g["lr"] - preset).abs() < 1e-12]
        base_val = float(base["final_val"].iloc[0]) if len(base) else float("nan")
        best = ok.loc[ok["final_val"].idxmin()] if len(ok) else None
        switch = best is not None and best["lr"] != preset and best["final_val"] < base_val * (1 - TOL)
        for _, r in g.iterrows():
            out.append({**r.to_dict(), "preset_lr": preset, "rel_to_preset": r["final_val"] / base_val - 1, "decision": (f"use {best['lr']:g}" if switch else f"keep {preset:g}")})
    return pd.DataFrame(out)
