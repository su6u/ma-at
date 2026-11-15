"""Export and import run records between storage roots. Import refuses mismatched schedule fingerprints or corpora; checkpoints and snapshots are skipped."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

SKIP = {"ckpt", "snapshots", "wandb", "LOCK"}


def corpus_id(run_dir: Path) -> str | None:
    env = run_dir / "env.json"
    if not env.exists():
        return None
    corpus = json.loads(env.read_text()).get("corpus")
    return json.dumps(corpus, sort_keys=True) if corpus else None


def hardware(run_dir: Path) -> dict | None:
    env = run_dir / "env.json"
    if not env.exists():
        return None
    e = json.loads(env.read_text())
    return {k: e.get(k) for k in ("gpus", "nvidia_smi", "torch", "cuda")}


def export_runs(exp_dir: str | Path, runs: list[str], out: str | Path) -> dict:
    exp = Path(exp_dir)
    sched = json.loads((exp / "schedule" / "schedule.json").read_text())
    manifest = {"experiment": exp.name, "schedule": sched["fingerprint"], "runs": {}}
    with tarfile.open(out, "w") as tar:
        tar.add(exp / "schedule", arcname="schedule")
        for name in runs:
            rd = exp / name
            if not (rd / "config.json").exists():
                raise FileNotFoundError(f"{rd} has no config.json")
            summary = json.loads((rd / "summary.json").read_text()) if (rd / "summary.json").exists() else {}
            manifest["runs"][name] = {"status": summary.get("status"), "step": summary.get("step"), "corpus": corpus_id(rd), "hardware": hardware(rd)}
            for p in sorted(rd.rglob("*")):
                rel = p.relative_to(rd)
                if p.is_file() and rel.parts[0] not in SKIP and not p.name.startswith("."):
                    tar.add(p, arcname=f"runs/{name}/{rel}")
        data = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return manifest


def import_runs(bundle: str | Path, exp_dir: str | Path, replace: bool = False) -> dict:
    exp = Path(exp_dir)
    exp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=exp) as tmp:
        with tarfile.open(bundle) as tar:
            tar.extractall(tmp, filter="data")
        t = Path(tmp)
        manifest = json.loads((t / "manifest.json").read_text())
        incoming = json.loads((t / "schedule" / "schedule.json").read_text())["fingerprint"]
        local = exp / "schedule" / "schedule.json"
        if local.exists():
            have = json.loads(local.read_text())["fingerprint"]
            if have != incoming:
                raise ValueError(f"schedule fingerprint {incoming} != local {have}")
        else:
            shutil.copytree(t / "schedule", exp / "schedule")
        present = {corpus_id(rd) for rd in exp.glob("r[0-9][0-9]") if rd.name not in manifest["runs"]} - {None}
        arriving = {r["corpus"] for r in manifest["runs"].values()} - {None}
        if len(present | arriving) > 1:
            raise ValueError(f"runs trained on different corpora: {sorted(present | arriving)}")
        for name in manifest["runs"]:
            dst = exp / name
            if dst.exists():
                if not replace:
                    raise FileExistsError(f"{dst} exists; pass replace=True to overwrite")
                shutil.rmtree(dst)
            shutil.move(str(t / "runs" / name), dst)
    return manifest
