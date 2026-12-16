"""Rendering smoke tests: figures are produced with the Agg backend from synthetic data."""

import matplotlib
import numpy as np
import pandas as pd

from stcp.eda import plots


def test_backend_is_agg():
    assert matplotlib.get_backend().lower() == "agg"


def test_figures_render_to_png(tmp_path):
    idx = pd.date_range("2012-03-05", periods=7 * 288, freq="5min")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.uniform(20, 70, (len(idx), 4)), index=idx, columns=["a", "b", "c", "d"])
    raw.iloc[10:20, 0] = 0.0
    profile = pd.DataFrame(
        {
            "mean": np.arange(24.0),
            "median": np.arange(24.0),
            "q25": np.arange(24.0) - 1,
            "q75": np.arange(24.0) + 1,
        },
        index=range(24),
    )
    matrix = pd.DataFrame(rng.uniform(40, 65, (7, 24)), index=range(7), columns=range(24))
    corr = raw.corr()
    paths = [
        plots.hourly_profile(profile, tmp_path / "h.png"),
        plots.weekday_hour_heatmap(matrix, "t", "c", tmp_path / "m.png"),
        plots.hourly_by_weekday(matrix, tmp_path / "w.png"),
        plots.representative_week(raw, {"rule_a": "a", "rule_b": "b"}, tmp_path / "r.png"),
        plots.correlation_heatmaps(corr, corr, list(corr.columns), tmp_path / "c.png"),
        plots.zero_run_lengths(np.array([1, 2, 300]), tmp_path / "z.png"),
    ]
    for p in paths:
        assert p.is_file()
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
