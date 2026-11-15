from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import GPT

STATS = ("nll", "mink", "minkpp", "ent")
MINK_FRAC = 0.2
HEAD_CHUNK = 256


@torch.no_grad()
def token_stats(model: GPT, rows: torch.Tensor, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Per-token NLL, Min-K%++ z-score and predictive entropy."""
    x, y = rows[:, :-1], rows[:, 1:]
    with torch.autocast(rows.device.type, dtype=dtype, enabled=dtype != torch.float32):
        h = model.hidden(x)
    out = {k: [] for k in ("nll", "z", "ent")}
    for s in range(0, h.size(1), HEAD_CHUNK):
        with torch.autocast(rows.device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = model.head(h[:, s : s + HEAD_CHUNK])
        logp = F.log_softmax(logits.float(), dim=-1)
        p = logp.exp()
        mu = (p * logp).sum(-1)
        sigma = (p * (logp - mu[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt()
        lp = logp.gather(-1, y[:, s : s + HEAD_CHUNK, None].long()).squeeze(-1)
        out["nll"].append(-lp)
        out["z"].append((lp - mu) / sigma)
        out["ent"].append(-mu)
    return {k: torch.cat(v, dim=1) for k, v in out.items()}


def reduce_stats(t: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    k = max(1, int(MINK_FRAC * t["nll"].size(1)))
    return {
        "nll": t["nll"].mean(1),
        "mink": t["nll"].topk(k, dim=1).values.mean(1),
        "minkpp": -t["z"].topk(k, dim=1, largest=False).values.mean(1),
        "ent": t["ent"].mean(1),
    }


class ProbeEvaluator:
    def __init__(self, model: GPT, unit_rows: np.ndarray, device: torch.device, eval_rows: int, dtype: torch.dtype, rank: int = 0, world: int = 1):
        self.model, self.device, self.eval_rows, self.dtype = model, device, eval_rows, dtype
        self.rank, self.world = rank, world
        self.rows = torch.from_numpy(unit_rows.astype(np.int32))

    def _local(self, unit_ids: np.ndarray, tokens: bool) -> tuple[np.ndarray, np.ndarray | None]:
        ids = unit_ids[self.rank :: self.world]
        out = np.zeros((len(ids), len(STATS)), dtype=np.float32)
        tok = np.zeros((len(ids), self.rows.shape[1] - 1), dtype=np.float16) if tokens else None
        was_training = self.model.training
        self.model.eval()
        for s in range(0, len(ids), self.eval_rows):
            chunk = ids[s : s + self.eval_rows]
            pad = np.resize(chunk, min(self.eval_rows, 1 << (len(chunk) - 1).bit_length()))
            rows = self.rows[pad].to(self.device, non_blocking=True)
            ts = token_stats(self.model, rows, self.dtype)
            red = reduce_stats(ts)
            out[s : s + len(chunk)] = torch.stack([red[k] for k in STATS], 1)[: len(chunk)].cpu().numpy()
            if tok is not None:
                tok[s : s + len(chunk)] = ts["nll"][: len(chunk)].half().cpu().numpy()
        self.model.train(was_training)
        return out, tok

    def __call__(self, unit_ids: np.ndarray, tokens: bool = False):
        """Returns (ids, stats[n, len(STATS)]) or, with tokens=True, (ids, stats, per-token NLL float16[n, L])."""
        unit_ids = np.asarray(unit_ids, dtype=np.int64)
        local, tok = self._local(unit_ids, tokens)
        if self.world > 1:
            import torch.distributed as dist

            gathered: list = [None] * self.world
            dist.all_gather_object(gathered, (local, tok))
            unit_ids = np.concatenate([unit_ids[r :: self.world] for r in range(self.world)])
            local = np.concatenate([g[0] for g in gathered])
            tok = np.concatenate([g[1] for g in gathered]) if tokens else None
        return (unit_ids, local, tok) if tokens else (unit_ids, local)
