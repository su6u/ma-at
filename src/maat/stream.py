from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch
import xxhash

from .data import Corpus
from .schedule import Schedule, canary_rows

CORPUS_SEED = 0


def unit_token_rows(corpus: Corpus, schedule: Schedule, vocab: int, seed: int) -> np.ndarray:
    u = schedule.units
    rows = np.zeros((len(u), corpus.seq_len + 1), dtype=np.uint16)
    nat = u["kind"].eq("natural").to_numpy()
    idx = u["pool_index"].to_numpy()
    rows[nat] = corpus.probe[idx[nat]]
    can = ~nat
    rows[can] = canary_rows(int(can.sum()), corpus.seq_len, vocab, seed)[idx[can]]
    return rows


@dataclass
class Batch:
    step: int
    tokens: torch.Tensor
    probe_local_rows: np.ndarray
    probe_unit_ids: np.ndarray
    probe_slots: np.ndarray
    digest: int
    bg_digest: int = 0


class BatchStream:
    """Deterministic batches for one inclusion row.

    Row r of step s is background chunk perm[s * B + r] unless a probe slot owns (s, r); an owned slot
    holds the unit's row if included, else filler row `slot`. data_seed permutes a fixed chunk set.
    digest hashes the full batch; bg_digest hashes it with probe-owned rows zeroed."""

    def __init__(self, corpus: Corpus, schedule: Schedule, unit_rows: np.ndarray, inclusion_row: int, data_seed: int, rank: int = 0, world: int = 1, prefetch: int = 4):
        self.corpus, self.schedule, self.unit_rows = corpus, schedule, unit_rows
        B = schedule.batch_rows
        if B % world:
            raise ValueError(f"batch_rows={B} not divisible by world={world}")
        need = schedule.steps * B
        if need > corpus.n_chunks:
            raise ValueError(f"background has {corpus.n_chunks} chunks, need {need} for a single epoch")
        if len(schedule.exposures) > len(corpus.filler):
            raise ValueError(f"filler pool {len(corpus.filler)} < {len(schedule.exposures)} slots")
        chunks = np.random.default_rng([CORPUS_SEED, 0xBA7C]).permutation(corpus.n_chunks)[:need]
        self.perm = np.random.default_rng([data_seed, 0x0D7A]).permutation(chunks)
        self.include = schedule.inclusion[inclusion_row]
        self.rank, self.world, self.local = rank, world, B // world
        self.prefetch = prefetch

    def global_batch(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        B = self.schedule.batch_rows
        ids = self.perm[step * B : (step + 1) * B]
        rows = np.stack([self.corpus.chunk(int(i)) for i in ids])
        slots = self.schedule.slots_at(step)
        r, u, sl = slots["row"].to_numpy(), slots["unit_id"].to_numpy(), slots["slot"].to_numpy()
        inc = self.include[u]
        rows[r[inc]] = self.unit_rows[u[inc]]
        rows[r[~inc]] = self.corpus.filler[sl[~inc]]
        return rows, r[inc], u[inc], sl[inc]

    def background_digest(self, step: int, rows: np.ndarray) -> int:
        bg = rows.copy()
        bg[self.schedule.slots_at(step)["row"].to_numpy()] = 0
        return xxhash.xxh64_intdigest(bg.tobytes())

    def get(self, step: int) -> Batch:
        rows, pr, pu, ps = self.global_batch(step)
        digest = xxhash.xxh64_intdigest(rows.tobytes())
        lo, hi = self.rank * self.local, (self.rank + 1) * self.local
        mine = (pr >= lo) & (pr < hi)
        return Batch(step, torch.from_numpy(rows[lo:hi].astype(np.int64)), pr[mine] - lo, pu[mine], ps[mine], digest, self.background_digest(step, rows))

    def iterate(self, start: int, stop: int):
        q: queue.Queue = queue.Queue(self.prefetch)
        stop_flag = threading.Event()

        def worker():
            for s in range(start, stop):
                if stop_flag.is_set():
                    return
                b = self.get(s)
                b.tokens = b.tokens.pin_memory() if torch.cuda.is_available() else b.tokens
                q.put(b)
            q.put(None)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        try:
            while (b := q.get()) is not None:
                yield b
        finally:
            stop_flag.set()
