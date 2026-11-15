from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xxhash

EOT = 50256
TOKEN_DTYPE = np.uint16
PROBE_FRAC = 0.03
FILLER_FRAC = 0.06
VAL_FRAC = 0.005

FINEWEB = {
    "fineweb-edu-10BT": ("HuggingFaceFW/fineweb-edu", "sample/10BT"),
    "fineweb-edu-100BT": ("HuggingFaceFW/fineweb-edu", "sample/100BT"),
}


def _unit(key: str, salt: str) -> float:
    return xxhash.xxh64_intdigest(f"{salt}:{key}") / 2**64


def _text_hash(text: str) -> int:
    return xxhash.xxh64_intdigest(" ".join(text.lower().split()))


def _split(doc_id: str, n_tokens: int, seq_len: int) -> str:
    u = _unit(doc_id, "split")
    if n_tokens >= seq_len:
        if u < PROBE_FRAC:
            return "probe"
        if u < PROBE_FRAC + FILLER_FRAC:
            return "filler"
    return "val" if _unit(doc_id, "val") < VAL_FRAC else "background"


def _tokenize_file(args: tuple[str, str, int]) -> dict:
    path, tmp_dir, seq_len = args
    import pyarrow.parquet as pq
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    stem = Path(tmp_dir) / Path(path).stem
    streams = {"background": [], "val": []}
    rows = {"probe": [], "filler": []}
    meta = {"probe": [], "filler": []}
    hashes = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["id", "text", "url"], batch_size=2048):
        ids, texts, urls = (batch.column(c).to_pylist() for c in ("id", "text", "url"))
        toks = enc.encode_ordinary_batch(texts, num_threads=4)
        for doc_id, text, url, t in zip(ids, texts, urls, toks, strict=False):
            h = _text_hash(text)
            hashes.append(h)
            split = _split(doc_id, len(t), seq_len)
            if split in rows:
                rows[split].append(np.array([EOT] + t[:seq_len], dtype=TOKEN_DTYPE))
                meta[split].append((doc_id, url or "", h, len(t)))
            else:
                streams[split].append(np.array([EOT] + t, dtype=TOKEN_DTYPE))
    out = {"hashes": np.array(hashes, dtype=np.uint64)}
    for name, parts in streams.items():
        arr = np.concatenate(parts) if parts else np.zeros(0, TOKEN_DTYPE)
        arr.tofile(f"{stem}.{name}.bin")
        out[f"{name}_tokens"] = int(arr.size)
    for name, parts in rows.items():
        arr = np.stack(parts) if parts else np.zeros((0, seq_len + 1), TOKEN_DTYPE)
        np.save(f"{stem}.{name}.npy", arr)
        out[f"{name}_meta"] = meta[name]
    out["stem"] = str(stem)
    return out


def _concat_bins(parts: list[str], dst: Path) -> int:
    with open(dst, "wb") as f:
        for p in parts:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, f)
        return f.tell() // np.dtype(TOKEN_DTYPE).itemsize


def prepare_fineweb(out_dir: str, dataset: str = "fineweb-edu-10BT", seq_len: int = 1024, workers: int | None = None, max_files: int | None = None) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    repo, prefix = FINEWEB[dataset]
    out = Path(out_dir)
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet"))
    files = files[:max_files] if max_files else files
    local = [hf_hub_download(repo, f, repo_type="dataset") for f in files]
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_tokenize_file, [(p, str(tmp), seq_len) for p in local]))
    return _finalize(out, results, seq_len, {"dataset": dataset, "repo": repo, "files": files})


def _finalize(out: Path, results: list[dict], seq_len: int, source: dict) -> dict:
    hashes, counts = np.unique(np.concatenate([r["hashes"] for r in results]), return_counts=True)
    dup = set(hashes[counts > 1].tolist())
    stats = {"seq_len": seq_len, "tokenizer": "gpt2", "eot": EOT, **source, "n_docs": int(counts.sum()), "n_dup_hashes": len(dup)}
    for name in ("background", "val"):
        stats[f"{name}_tokens"] = _concat_bins([f"{r['stem']}.{name}.bin" for r in results], out / f"{name}.bin")
    import pandas as pd

    for name in ("probe", "filler"):
        arrs, metas = [], []
        for r in results:
            arr = np.load(f"{r['stem']}.{name}.npy")
            keep = np.array([m[2] not in dup for m in r[f"{name}_meta"]], dtype=bool)
            arrs.append(arr[keep] if arr.size else arr)
            metas += [m for m, k in zip(r[f"{name}_meta"], keep, strict=False) if k]
        arr = np.concatenate(arrs)
        order = np.random.default_rng(0).permutation(len(arr))
        np.save(out / f"{name}.npy", arr[order])
        pd.DataFrame([metas[i] for i in order], columns=["doc_id", "url", "text_hash", "n_tokens"]).to_parquet(out / f"{name}_meta.parquet")
        stats[f"{name}_rows"] = int(len(arr))
        stats[f"{name}_dropped_dups"] = int(sum(len(r[f"{name}_meta"]) for r in results) - len(arr))
    stats["file_hashes"] = {f: _file_hash(out / f) for f in ("background.bin", "val.bin", "probe.npy", "filler.npy")}
    (out / "meta.json").write_text(json.dumps(stats, indent=2))
    shutil.rmtree(out / "tmp", ignore_errors=True)
    return stats


def _file_hash(path: Path, chunk: int = 1 << 24) -> str:
    """Content hash so corpora prepared on different machines can be checked for identity."""
    h = xxhash.xxh3_64()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def prepare_synthetic(out_dir: str, seq_len: int = 64, vocab: int = 512, n_docs: int = 16000, seed: int = 0) -> dict:
    """Order-1 Markov corpus with 4 successors per token so tiny models learn it in a few hundred steps."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    succ = rng.integers(0, vocab, size=(vocab, 4))
    split = rng.choice(["probe", "filler", "val", "background"], size=n_docs, p=[0.1, 0.15, 0.02, 0.73])
    streams = {"background": [], "val": []}
    rows = {"probe": [], "filler": []}
    meta = {"probe": [], "filler": []}
    hashes = []
    for i in range(n_docs):
        n = int(rng.integers(seq_len, seq_len * 3)) if split[i] in rows else int(rng.integers(8, seq_len * 3))
        t = np.empty(n, dtype=np.int64)
        t[0] = rng.integers(vocab)
        choice = rng.integers(0, 4, size=n)
        for j in range(1, n):
            t[j] = succ[t[j - 1], choice[j]]
        hashes.append(xxhash.xxh64_intdigest(t.tobytes()))
        if split[i] in rows:
            rows[split[i]].append(np.concatenate([[EOT], t[:seq_len]]).astype(TOKEN_DTYPE))
            meta[split[i]].append((f"syn-{i}", "", hashes[-1], n))
        else:
            streams[split[i]].append(np.concatenate([[EOT], t]).astype(TOKEN_DTYPE))
    stem = tmp / "syn"
    for name, parts in streams.items():
        np.concatenate(parts).astype(TOKEN_DTYPE).tofile(f"{stem}.{name}.bin")
    result = {"stem": str(stem), "hashes": np.array(hashes, dtype=np.uint64)}
    for name, parts in rows.items():
        np.save(f"{stem}.{name}.npy", np.stack(parts))
        result[f"{name}_meta"] = meta[name]
    return _finalize(out, [result], seq_len, {"dataset": "synthetic", "vocab": vocab, "seed": seed})


@dataclass
class Corpus:
    root: Path
    seq_len: int
    background: np.memmap
    val: np.memmap
    probe: np.ndarray
    filler: np.ndarray
    meta: dict

    @classmethod
    def open(cls, root: str) -> Corpus:
        p = Path(root)
        meta = json.loads((p / "meta.json").read_text())
        return cls(
            root=p,
            seq_len=meta["seq_len"],
            background=np.memmap(p / "background.bin", dtype=TOKEN_DTYPE, mode="r"),
            val=np.memmap(p / "val.bin", dtype=TOKEN_DTYPE, mode="r"),
            probe=np.load(p / "probe.npy", mmap_mode="r"),
            filler=np.load(p / "filler.npy", mmap_mode="r"),
            meta=meta,
        )

    @property
    def n_chunks(self) -> int:
        return (len(self.background) - 1) // self.seq_len

    def chunk(self, i: int) -> np.ndarray:
        s = i * self.seq_len
        return np.asarray(self.background[s : s + self.seq_len + 1])

    def val_rows(self, n: int) -> np.ndarray:
        L = self.seq_len
        n = min(n, (len(self.val) - 1) // L)
        return np.stack([np.asarray(self.val[i * L : i * L + L + 1]) for i in range(n)])
