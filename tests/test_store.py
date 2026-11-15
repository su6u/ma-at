import json

import numpy as np
import pandas as pd

from maat.telemetry import Store, read_table, read_tokens


def test_truncate_keeps_exactly_what_the_checkpoint_covers(tmp_path):
    st = Store(tmp_path)
    for lo, hi in ((0, 499), (500, 999), (1000, 1499)):
        st.append("steps", pd.DataFrame({"step": np.arange(lo, hi + 1)}))
        st.append("grid", pd.DataFrame({"step": np.arange(lo + 1, hi + 2), "unit_id": 0}))
        st.append_tokens("panel_tokens", lo + 1, np.array([3]), np.ones((1, 4)))
        st.append_tokens("panel_tokens", hi + 1, np.array([3]), np.ones((1, 4)))
        st.scalars(hi + 1, {"x": 1.0})
        st.flush()
    st.truncate_after(1000)
    assert read_table(tmp_path, "steps")["step"].max() == 999
    assert read_table(tmp_path, "steps")["step"].is_unique
    assert read_table(tmp_path, "grid")["step"].max() == 1000
    assert read_tokens(tmp_path)["step"].max() == 1000
    lines = (tmp_path / "scalars.jsonl").read_text().splitlines()
    assert len(lines) == 2


def test_truncate_mid_part(tmp_path):
    st = Store(tmp_path)
    st.append("exposure", pd.DataFrame({"step": [998, 999, 1000, 1001]}))
    st.append("focal", pd.DataFrame({"step": [999, 1000, 1001], "unit_id": 1}))
    st.flush()
    st.truncate_after(1000)
    assert read_table(tmp_path, "exposure")["step"].tolist() == [998, 999]
    assert read_table(tmp_path, "focal")["step"].tolist() == [999, 1000]


def test_truncate_tolerates_partial_last_line_and_trims_events(tmp_path):
    st = Store(tmp_path)
    for step, kind in ((0, "start"), (500, "checkpoint"), (700, "spike"), (999, "spike"), (1000, "spike"), (1000, "checkpoint"), (1250, "fingerprint"), (1500, "checkpoint")):
        st.event(kind, step)
    with open(tmp_path / "events.jsonl", "a") as f:
        f.write('{"t": 1, "step": 17, "ki')
    st.scalars(900, {"a": 1.0})
    st.scalars(1100, {"a": 2.0})
    with open(tmp_path / "scalars.jsonl", "a") as f:
        f.write('{"step": 12')
    st.truncate_after(1000)
    ev = [(json.loads(ln)["kind"], json.loads(ln)["step"]) for ln in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert ev == [("start", 0), ("checkpoint", 500), ("spike", 700), ("spike", 999), ("checkpoint", 1000)]
    assert [json.loads(ln)["step"] for ln in (tmp_path / "scalars.jsonl").read_text().splitlines()] == [900]
