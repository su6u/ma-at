"""Near-duplicate check of probe units against all trainable text (background chunks and
filler rows) and against the other probes.

Per unit: 13-gram overlap fraction, longest exact match from consecutive shared 13-grams, and overlap
with the other probes. Flag: longest match >= 50 tokens or overlap fraction >= 0.8."""

from __future__ import annotations

import numpy as np
import pandas as pd

N = 13
MATCH_FLAG = 50
FRAC_FLAG = 0.8
_P = np.uint64(1099511628211)


def ngram_hashes(rows: np.ndarray, n: int = N) -> np.ndarray:
    """[R, L] tokens -> [R, L - n + 1] uint64 polynomial hashes of every n-gram inside each row."""
    rows = np.asarray(rows, dtype=np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(rows, n, axis=1)
    h = np.zeros(win.shape[:2], dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * _P + win[..., j] + np.uint64(1)
    return h


def _hash_set(rows: np.ndarray, batch: int = 4096) -> np.ndarray:
    parts = [np.unique(ngram_hashes(rows[i : i + batch])) for i in range(0, len(rows), batch)]
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint64)


def _longest_run(b: np.ndarray) -> int:
    if not b.any():
        return 0
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def _shared_across_units(H: np.ndarray) -> np.ndarray:
    """Hashes that occur in at least two different units."""
    h = H.ravel()
    u = np.repeat(np.arange(H.shape[0]), H.shape[1])
    order = np.lexsort((u, h))
    h, u = h[order], u[order]
    keep = np.r_[True, (h[1:] != h[:-1]) | (u[1:] != u[:-1])]
    uniq, counts = np.unique(h[keep], return_counts=True)
    return uniq[counts > 1]


def unit_overlap(unit_rows: np.ndarray, train_rows: np.ndarray, unit_ids: np.ndarray | None = None) -> pd.DataFrame:
    """unit_rows/train_rows include the leading EOT; it is dropped so boundary tokens never match."""
    units = np.asarray(unit_rows)[:, 1:]
    H = ngram_hashes(units)
    hit = np.isin(H, _hash_set(np.asarray(train_rows)[:, 1:]))
    cross = np.isin(H, _shared_across_units(H))
    longest = np.array([_longest_run(r) for r in hit])
    out = pd.DataFrame(
        {
            "unit_id": np.arange(len(units)) if unit_ids is None else unit_ids,
            "train_overlap_frac": hit.mean(1),
            "longest_match_tokens": np.where(longest > 0, longest + N - 1, 0),
            "probe_overlap_frac": cross.mean(1),
            "longest_probe_match_tokens": [(r + N - 1) if (r := _longest_run(c)) else 0 for c in cross],
        }
    )
    out["dup_flag"] = (
        (out["longest_match_tokens"] >= MATCH_FLAG) | (out["train_overlap_frac"] >= FRAC_FLAG) | (out["longest_probe_match_tokens"] >= MATCH_FLAG) | (out["probe_overlap_frac"] >= FRAC_FLAG)
    )
    return out


def experiment_overlap(cfg) -> pd.DataFrame:
    from .data import Corpus
    from .stream import CORPUS_SEED, unit_token_rows
    from .train import experiment_schedule

    corpus = Corpus.open(cfg.data_dir)
    sched = experiment_schedule(cfg, corpus, write=True)
    rows = unit_token_rows(corpus, sched, corpus.meta.get("vocab", 50256), cfg.probe.schedule_seed)
    need = cfg.steps * cfg.batch_rows
    chunks = np.random.default_rng([CORPUS_SEED, 0xBA7C]).permutation(corpus.n_chunks)[:need]
    L = corpus.seq_len
    bg = np.stack([np.asarray(corpus.background[i * L : i * L + L + 1]) for i in np.sort(chunks)])
    fill = np.asarray(corpus.filler[np.sort(sched.exposures["slot"].to_numpy())])
    return unit_overlap(rows, np.concatenate([bg, fill]), sched.units["unit_id"].to_numpy())
