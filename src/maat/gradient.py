"""First-order attribution of each unit's loss change between snapshots to parameter groups:
dL_u ~= sum_g <grad_g L_u(theta_a), delta_g>, one batched forward-mode JVP per group."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import ModelConfig
from .model import GPT, token_nll


def coarse_group(name: str) -> str:
    if name.startswith("blocks."):
        i, sub = name.split(".")[1:3]
        return "norms" if sub.endswith("norm") else f"L{int(i):02d}.{sub}"
    return "norms" if name.startswith("norm.") else name.split(".")[0]


def load_snapshot(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}


@torch.no_grad()
def _row_nll(model: GPT, params: dict, rows: torch.Tensor) -> torch.Tensor:
    return token_nll(functional_call(model, params, (rows[:, :-1],)), rows[:, 1:]).mean(1)


def interval_attribution(cfg: ModelConfig, snap_a: dict, snap_b: dict, rows: np.ndarray, device: torch.device, batch: int = 8) -> pd.DataFrame:
    model = GPT(cfg).to(device).eval()
    names = [n for n, _ in model.named_parameters()]
    pa = {n: snap_a[n].float() for n in names}
    pb = {n: snap_b[n].float() for n in names}
    groups = sorted({coarse_group(n) for n in names})
    zeros = {n: torch.zeros_like(pa[n]) for n in names}

    def f(p, x):
        return token_nll(functional_call(model, p, (x[:, :-1],)), x[:, 1:]).mean(1)

    out = {g: [] for g in groups}
    actual = []
    for s in range(0, len(rows), batch):
        x = torch.from_numpy(rows[s : s + batch].astype(np.int64)).to(device)
        with sdpa_kernel(SDPBackend.MATH):
            actual.append((_row_nll(model, pb, x) - _row_nll(model, pa, x)).cpu())
            for g in groups:
                tangent = {n: (pb[n] - pa[n]) if coarse_group(n) == g else zeros[n] for n in names}
                _, d = jvp(lambda p: f(p, x), (pa,), (tangent,))
                out[g].append(d.detach().cpu())
    df = pd.DataFrame({g: torch.cat(v).numpy() for g, v in out.items()})
    df["first_order"] = df[groups].sum(axis=1)
    df["actual"] = torch.cat(actual).numpy()
    return df


def attribution_over_run(run_dir: Path, cfg: ModelConfig, unit_ids: np.ndarray, unit_rows: np.ndarray, device: torch.device, max_intervals: int | None = None) -> pd.DataFrame:
    snaps = sorted((run_dir / "snapshots").glob("step*.pt"))
    snaps = snaps[: max_intervals + 1] if max_intervals else snaps
    parts = []
    prev = load_snapshot(snaps[0], device)
    for a, b in zip(snaps[:-1], snaps[1:], strict=True):
        cur = load_snapshot(b, device)
        df = interval_attribution(cfg, prev, cur, unit_rows[unit_ids], device)
        df.insert(0, "unit_id", unit_ids)
        df.insert(0, "step_b", int(b.stem[4:]))
        df.insert(0, "step_a", int(a.stem[4:]))
        parts.append(df)
        prev = cur
    return pd.concat(parts, ignore_index=True)
