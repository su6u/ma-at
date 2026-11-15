"""External validation on Pythia: per-document exposure dating from the public checkpoints.

Data: EleutherAI/pile-{standard,deduped}-pythia-preshuffled, raw uint16 rows of 2049 tokens,
21 shards of 30e9 bytes (last one shorter). Step s consumes rows [1024 s, 1024 (s + 1)).
The standard models train for < 1 epoch, so each row is seen once (content may still repeat in the Pile).
At checkpoint c every row with step >= c is unseen, which supplies a same-distribution null at each interval.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .probe import STATS, reduce_stats

ROW_TOKENS = 2049
ROWS_PER_STEP = 1024
SHARD_BYTES = 30_000_000_000
N_SHARDS = 21
TOTAL_STEPS = 143_000
CHECKPOINTS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512] + list(range(1000, TOTAL_STEPS + 1, 1000))


def _shard_path(repo: str, i: int) -> str:
    return f"datasets/{repo}/document-{i:05d}-of-00020.bin"


def read_rows(row_ids: np.ndarray, repo: str = "EleutherAI/pile-standard-pythia-preshuffled") -> np.ndarray:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    out = np.empty((len(row_ids), ROW_TOKENS), dtype=np.uint16)
    nbytes = ROW_TOKENS * 2
    handles: dict[int, object] = {}
    try:
        for k, r in enumerate(row_ids):
            start = int(r) * nbytes
            buf = b""
            while len(buf) < nbytes:
                pos = start + len(buf)
                sh, off = divmod(pos, SHARD_BYTES)
                if sh not in handles:
                    handles[sh] = fs.open(_shard_path(repo, sh), "rb", block_size=1 << 20)
                f = handles[sh]
                f.seek(off)
                buf += f.read(min(nbytes - len(buf), SHARD_BYTES - off))
            out[k] = np.frombuffer(buf, dtype=np.uint16)
    finally:
        for f in handles.values():
            f.close()
    return out


def sample_rows(n_steps: int, rows_per_step: int, seed: int = 0, lo: int = 0, hi: int = TOTAL_STEPS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.choice(np.arange(lo, hi), size=n_steps, replace=False))
    recs = [(s, s * ROWS_PER_STEP + int(r)) for s in steps for r in rng.choice(ROWS_PER_STEP, size=rows_per_step, replace=False)]
    return pd.DataFrame(recs, columns=["step", "row_id"])


@torch.no_grad()
def evaluate_checkpoints(model_name: str, rows: np.ndarray, checkpoints: list[int], out_dir: Path, device: torch.device, batch: int = 16) -> None:
    from transformers import GPTNeoXForCausalLM

    from .probe import HEAD_CHUNK

    out_dir.mkdir(parents=True, exist_ok=True)
    x_all = torch.from_numpy(rows.astype(np.int64))
    for c in checkpoints:
        path = out_dir / f"step{c:06d}.parquet"
        if path.exists():
            continue
        with tempfile.TemporaryDirectory() as cache:
            model = GPTNeoXForCausalLM.from_pretrained(model_name, revision=f"step{c}", torch_dtype=torch.bfloat16, cache_dir=cache).to(device).eval()
        res = []
        for s in range(0, len(x_all), batch):
            x = x_all[s : s + batch].to(device)
            h = model.gpt_neox(x[:, :-1]).last_hidden_state
            tok = {"nll": [], "z": [], "ent": []}
            for t in range(0, h.size(1), HEAD_CHUNK):
                logp = torch.log_softmax(model.embed_out(h[:, t : t + HEAD_CHUNK]).float(), -1)
                p = logp.exp()
                mu = (p * logp).sum(-1)
                sigma = (p * (logp - mu[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt()
                lp = logp.gather(-1, x[:, 1 + t : 1 + t + HEAD_CHUNK, None]).squeeze(-1)
                tok["nll"].append(-lp)
                tok["z"].append((lp - mu) / sigma)
                tok["ent"].append(-mu)
            red = reduce_stats({k: torch.cat(v, 1) for k, v in tok.items()})
            res.append(torch.stack([red[k] for k in STATS], 1).cpu().numpy())
        df = pd.DataFrame(np.concatenate(res), columns=list(STATS))
        df.insert(0, "idx", np.arange(len(df)))
        df.insert(0, "ckpt", c)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.rename(path)
        del model
        torch.cuda.empty_cache()


def load_matrix(out_dir: Path, stat: str = "nll") -> tuple[np.ndarray, np.ndarray]:
    parts = sorted(out_dir.glob("step*.parquet"))
    ck = np.array([int(p.stem[4:]) for p in parts])
    M = np.stack([pd.read_parquet(p).sort_values("idx")[stat].to_numpy() for p in parts], 1)
    return ck, M


def event_study(ck: np.ndarray, M: np.ndarray, exposure: np.ndarray, max_lag: int = 40) -> pd.DataFrame:
    """Per-interval loss change of exposed rows minus the median change of rows still unseen at both ends,
    aligned on the interval containing the exposure. Lag 0 = the exposure interval; negative lags are placebos."""
    D = np.diff(M, axis=1)
    lo, hi = ck[:-1], ck[1:]
    exp_i = np.searchsorted(ck, exposure, side="right") - 1
    resid = np.full_like(D, np.nan)
    for i in range(D.shape[1]):
        null = exposure >= hi[i]
        if null.sum() >= 32:
            resid[:, i] = D[:, i] - np.median(D[null, i])
    rows = []
    for lag in range(-5, max_lag + 1):
        i = exp_i + lag
        ok = (i >= 0) & (i < D.shape[1]) & (lo[np.clip(i, 0, len(lo) - 1)] >= 1000)
        v = resid[np.flatnonzero(ok), i[ok]]
        v = v[np.isfinite(v)]
        if len(v) > 10:
            rows.append({"lag_intervals": lag, "effect": v.mean(), "se": v.std() / np.sqrt(len(v)), "n": len(v)})
    return pd.DataFrame(rows)


def date_rows(ck: np.ndarray, M: np.ndarray, exposure: np.ndarray) -> dict:
    """Blind change-point dating on the 1000-step checkpoint grid, using per-interval unseen-row nulls."""
    keep = ck >= 1000
    ck, M = ck[keep], M[:, keep]
    D = np.diff(M, axis=1)
    hi = ck[1:]
    Z = np.full_like(D, np.nan)
    for i in range(D.shape[1]):
        null = exposure >= hi[i]
        if null.sum() >= 32:
            med = np.median(D[null, i])
            mad = 1.4826 * np.median(np.abs(D[null, i] - med))
            Z[:, i] = (D[:, i] - med) / mad
    valid = (exposure >= ck[0]) & (exposure < ck[-1])
    true_i = np.searchsorted(ck, exposure, side="right") - 1
    pred = np.argmin(np.where(np.isfinite(Z), Z, np.inf), 1)
    from scipy import stats as sps

    from .stats import mean_ci, mutual_information_bits

    p, t = pred[valid], true_i[valid]
    acc, lo, hi_ = mean_ci((p == t).astype(float))
    return {
        "n": int(valid.sum()),
        "n_intervals": D.shape[1],
        "acc": acc,
        "acc_lo": lo,
        "acc_hi": hi_,
        "chance": 1 / D.shape[1],
        "acc_pm1": float((np.abs(p - t) <= 1).mean()),
        "spearman": float(sps.spearmanr(p, t).statistic),
        "mi_bits": mutual_information_bits(p, t),
    }
