import json

import pytest

from maat.records import export_runs, import_runs


def make_exp(root, fingerprint="abc", corpus="h1", runs=("r00", "r01")):
    exp = root / "e1"
    (exp / "schedule").mkdir(parents=True)
    (exp / "schedule" / "schedule.json").write_text(json.dumps({"fingerprint": fingerprint}))
    for r in runs:
        rd = exp / r
        (rd / "tables" / "grid").mkdir(parents=True)
        (rd / "tables" / "grid" / "00000000-00000010.parquet").write_bytes(b"x")
        (rd / "ckpt").mkdir()
        (rd / "ckpt" / "latest.pt").write_bytes(b"big")
        (rd / "config.json").write_text("{}")
        (rd / "env.json").write_text(json.dumps({"corpus": {"file_hashes": {"background.bin": corpus}}}))
        (rd / "summary.json").write_text(json.dumps({"status": "done", "step": 10}))
    return exp


def test_roundtrip_skips_checkpoints(tmp_path):
    src = make_exp(tmp_path / "a")
    m = export_runs(src, ["r00", "r01"], tmp_path / "b.tar")
    assert m["schedule"] == "abc" and m["runs"]["r00"]["status"] == "done"
    make_exp(tmp_path / "home", runs=("r02",))
    dst = tmp_path / "home" / "e1"
    import_runs(tmp_path / "b.tar", dst)
    assert (dst / "r00" / "tables" / "grid" / "00000000-00000010.parquet").exists()
    assert not (dst / "r00" / "ckpt").exists()
    with pytest.raises(FileExistsError):
        import_runs(tmp_path / "b.tar", dst)
    import_runs(tmp_path / "b.tar", dst, replace=True)


def test_refuses_mismatched_schedule_or_corpus(tmp_path):
    src = make_exp(tmp_path / "a")
    export_runs(src, ["r00"], tmp_path / "b.tar")
    make_exp(tmp_path / "s", fingerprint="zzz", runs=("r05",))
    with pytest.raises(ValueError, match="schedule"):
        import_runs(tmp_path / "b.tar", tmp_path / "s" / "e1")
    make_exp(tmp_path / "c", corpus="h2", runs=("r05",))
    with pytest.raises(ValueError, match="corpora"):
        import_runs(tmp_path / "b.tar", tmp_path / "c" / "e1")
