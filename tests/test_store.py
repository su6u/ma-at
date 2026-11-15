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
