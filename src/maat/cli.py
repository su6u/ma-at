from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from .config import RunConfig
from .experiments import launches


def apply_overrides(cfg: RunConfig, items: list[str]) -> RunConfig:
    for item in items:
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        path = key.split(".")

        def set_in(obj, keys):
            if len(keys) == 1:
                if keys[0] not in {f.name for f in dataclasses.fields(obj)}:
                    raise KeyError(f"unknown config key {key}")
                cur = getattr(obj, keys[0])
                v = tuple(value) if isinstance(cur, tuple) else value
                return dataclasses.replace(obj, **{keys[0]: v})
            return dataclasses.replace(obj, **{keys[0]: set_in(getattr(obj, keys[0]), keys[1:])})

        cfg = set_in(cfg, path)
    return cfg


def resolve(experiment: str, index: int, overrides: list[str] | None = None):
    launch = launches(experiment)[index]
    return dataclasses.replace(launch, cfg=apply_overrides(launch.cfg, overrides or []))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser("maat")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="fineweb-edu-10BT")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-files", type=int)
    p.add_argument("--synthetic", action="store_true")

    p = sub.add_parser("train")
    p.add_argument("experiment")
    p.add_argument("index", type=int)
    p.add_argument("--set", nargs="*", default=[])

    p = sub.add_parser("analyze")
    p.add_argument("exp_dir")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--include-flagged", action="store_true", help="sensitivity analysis: keep near-duplicate units")
    p.add_argument("--allow-incomplete", action="store_true", help="analyze a fleet that fails the completeness check; primary gates become not evaluable")

    p = sub.add_parser("overlap", help="near-duplicate check of probe units against training text")
    p.add_argument("experiment")

    p = sub.add_parser("lr-report", help="compare validation loss across an LR sanity sweep")
    p.add_argument("exp_dirs", nargs="+")

    p = sub.add_parser("export-runs")
    p.add_argument("exp_dir")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("import-runs")
    p.add_argument("bundle")
    p.add_argument("exp_dir")
    p.add_argument("--replace", action="store_true")

    p = sub.add_parser("attribution")
    p.add_argument("experiment")
    p.add_argument("index", type=int)
    p.add_argument("--n-units", type=int, default=2048)
    p.add_argument("--max-intervals", type=int)

    p = sub.add_parser("pythia-eval")
    p.add_argument("--model", default="EleutherAI/pythia-160m")
    p.add_argument("--out", required=True)
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--rows-per-step", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("pythia-analyze")
    p.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        from .data import prepare_fineweb, prepare_synthetic

        stats = prepare_synthetic(a.out, seq_len=a.seq_len) if a.synthetic else prepare_fineweb(a.out, a.dataset, a.seq_len, max_files=a.max_files)
        print(json.dumps(stats, indent=2))
    elif a.cmd == "train":
        from .train import train

        print(json.dumps(train(resolve(a.experiment, a.index, a.set).cfg), indent=2))
    elif a.cmd == "analyze":
        from .analysis import analyze
        from .report import log_to_wandb, write_report

        res = analyze(a.exp_dir, include_flagged=a.include_flagged, allow_incomplete=a.allow_incomplete)
        out = Path(a.exp_dir) / ("analysis_with_flagged" if a.include_flagged else "analysis")
        print(write_report(res, out, Path(a.exp_dir).name))
        if a.wandb:
            log_to_wandb(res, out, Path(a.exp_dir).name)
    elif a.cmd == "overlap":
        from .overlap import experiment_overlap
        from .train import run_dir

        cfg = resolve(a.experiment, 0).cfg
        df = experiment_overlap(cfg)
        out = run_dir(cfg).parent / "schedule" / "overlap.parquet"
        df.to_parquet(out)
        print(json.dumps({"path": str(out), "units": len(df), "flagged": int(df["dup_flag"].sum()), "max_longest_match": int(df["longest_match_tokens"].max())}, indent=2))
    elif a.cmd == "lr-report":
        from .lrcheck import lr_report

        print(lr_report(a.exp_dirs).to_string(index=False))
    elif a.cmd == "export-runs":
        from .records import export_runs

        print(json.dumps(export_runs(a.exp_dir, a.runs, a.out), indent=2))
    elif a.cmd == "import-runs":
        from .records import import_runs

        print(json.dumps(import_runs(a.bundle, a.exp_dir, a.replace), indent=2))
    elif a.cmd == "attribution":
        _attribution(a)
    elif a.cmd == "pythia-eval":
        _pythia_eval(a)
    elif a.cmd == "pythia-analyze":
        _pythia_analyze(a)


def _attribution(a) -> None:
    import numpy as np
    import torch

    from .data import Corpus
    from .gradient import attribution_over_run
    from .stream import unit_token_rows
    from .train import experiment_schedule, run_dir

    cfg = resolve(a.experiment, a.index).cfg
    corpus = Corpus.open(cfg.data_dir)
    sched = experiment_schedule(cfg, corpus, write=False)
    rows = unit_token_rows(corpus, sched, corpus.meta.get("vocab", 50256), cfg.probe.schedule_seed)
    u = sched.units
    rng = np.random.default_rng(0)
    fleet = np.flatnonzero(u["group"].eq("fleet").to_numpy() & u["reps"].eq(1).to_numpy())
    held = np.flatnonzero(u["group"].eq("heldout").to_numpy())
    ids = np.sort(np.concatenate([rng.choice(fleet, a.n_units, replace=False), rng.choice(held, min(len(held), a.n_units // 4), replace=False)]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = attribution_over_run(run_dir(cfg), cfg.model, ids, rows, device, a.max_intervals)
    out = run_dir(cfg) / "attribution.parquet"
    df.to_parquet(out)
    print(out)


def _pythia_eval(a) -> None:
    import numpy as np
    import torch

    from .pythia import CHECKPOINTS, evaluate_checkpoints, read_rows, sample_rows

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = out / "rows.parquet"
    if not idx.exists():
        df = sample_rows(a.n_steps, a.rows_per_step, a.seed)
        np.save(out / "tokens.npy", read_rows(df["row_id"].to_numpy()))
        df.to_parquet(idx)
    tokens = np.load(out / "tokens.npy")
    evaluate_checkpoints(a.model, tokens, CHECKPOINTS, out / a.model.split("/")[-1], torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def _pythia_analyze(a) -> None:
    import pandas as pd

    from .pythia import date_rows, event_study, load_matrix

    out = Path(a.out)
    rows = pd.read_parquet(out / "rows.parquet")
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        ck, M = load_matrix(d)
        es = event_study(ck, M, rows["step"].to_numpy())
        es.to_parquet(d.with_name(f"{d.name}_event_study.parquet"))
        print(d.name, json.dumps(date_rows(ck, M, rows["step"].to_numpy()), indent=2))
        print(es.to_string(index=False))


if __name__ == "__main__":
    main()
