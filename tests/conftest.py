"""Estação sintética: 3.000 h com uma lacuna longa no treino e os três conjuntos."""
import numpy as np
import pandas as pd
import pytest

import common

GAP = slice(600, 620)
TRAIN_END, VAL_END = 2000, 2500


@pytest.fixture
def station(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 3000
    level = 20 + 5 * np.sin(np.arange(n) / 150) + np.cumsum(rng.normal(0, 0.02, n))
    segment = np.zeros(n)
    segment[GAP.stop:] = 1
    level[GAP] = segment[GAP] = np.nan
    split = np.array(["train"] * TRAIN_END + ["val"] * (VAL_END - TRAIN_END) + ["test"] * (n - VAL_END))
    df = pd.DataFrame({"level": level, "interpolated": False, "segment": segment, "split": split},
                      index=pd.date_range("2010-01-01", periods=n, freq="h", tz="UTC", name="time"))
    df.to_csv(tmp_path / "sintetica_hourly.csv")
    monkeypatch.setattr(common, "PROC_DIR", tmp_path)
    return "sintetica"
