"""Pré-processamento, conjunto de avaliação e métricas."""
import numpy as np
import pandas as pd
import pytest

import config
import preprocess
from common import L_MAX, load_station, metrics, sample_origins


def test_divisao_cronologica_do_artigo():
    train_end, val_end = config.split_bounds()
    assert train_end == pd.Timestamp("2016-05-07 18:00", tz="UTC")
    assert val_end == pd.Timestamp("2018-03-05 08:00", tz="UTC")


@pytest.mark.parametrize("h", [6, 168])
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_janelas_nao_cruzam_lacunas_nem_conjuntos(station, split, h):
    df = load_station(station)
    level, spl = df["level"].to_numpy(), df["split"].to_numpy()
    valid = [t for t in range(L_MAX - 1, len(df) - h)
             if not np.isnan(level[t - L_MAX + 1:t + h + 1]).any() and (spl[t - L_MAX + 1:t + h + 1] == split).all()]
    assert len(valid) > 0
    np.testing.assert_array_equal(sample_origins(df, h, split), valid)


def test_regra_das_8_horas(tmp_path, monkeypatch):
    """Lacuna de 8 h é interpolada; de 9 h é mantida e divide a série em dois segmentos."""
    idx = pd.date_range(config.START, config.END, freq="h", name="time")
    s = pd.Series(np.arange(len(idx)) * 0.001, index=idx)
    s.iloc[100:108] = np.nan
    s.iloc[200:209] = np.nan
    monkeypatch.setattr(preprocess, "hourly_series", lambda name: (s.copy(), {}))
    monkeypatch.setattr(preprocess, "PROC_DIR", tmp_path)
    monkeypatch.setattr(preprocess, "TAB_DIR", tmp_path)
    summary = preprocess.process("pembina")
    out = pd.read_csv(tmp_path / "pembina_hourly.csv")
    assert (summary["hours_interpolated"], summary["hours_removed"], summary["segments"]) == (8, 9, 2)
    np.testing.assert_allclose(out["level"][100:108], np.arange(100, 108) * 0.001, atol=1e-9)
    assert out["level"][200:209].isna().all()


def test_hampel_remove_so_o_pico():
    s = pd.Series(np.linspace(1, 2, 100))
    s[50] += 3
    clean, removed = preprocess.hampel(s)
    assert removed == 1 and np.isnan(clean[50])


def test_metricas():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics(y, y) == {"n": 4, "rmse": 0.0, "mae": 0.0, "nse": 1.0}
    assert metrics(y, np.full(4, y.mean()))["nse"] == pytest.approx(0)
    assert metrics(y, y + 2)["rmse"] == pytest.approx(2)
    assert metrics([], [])["n"] == 0
