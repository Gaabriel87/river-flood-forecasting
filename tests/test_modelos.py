"""Os atalhos de cálculo dos modelos dão o mesmo resultado que a conta direta."""
import numpy as np
import pytest
import torch

import nn as N
import sarima
from common import load_station, sample_origins
from final_report import diebold_mariano
from nn_experiment import MAX_BLOCKS
from random_forest import lag_matrix


def test_lag_matrix_termina_na_origem():
    X = lag_matrix(np.arange(10.0), np.array([4, 9]), 3)
    np.testing.assert_array_equal(X, [[2, 3, 4], [7, 8, 9]])


@pytest.mark.parametrize("K", [0, 1])
def test_sarima_vetorizado_igual_ao_statsmodels(station, K):
    df = load_station(station)
    p, q, h = 2, 1, 24
    params = [0.05] * (2 * K) + [0.5, 0.2, 0.1, 0.001]   # Fourier, AR, MA, variância
    origins = sample_origins(df, h, "val")[[0, 200]]
    fast = sarima.forecast_from(sarima.filter_full(params, df, p, q, K, False), origins, h)
    y = df["level"].to_numpy()
    for t, got in zip(origins, fast):
        res = sarima.build(y[:t + 1], p, q, K).filter(params)
        ref = res.get_forecast(h, exog=sarima.fourier(h, K, offset=t + 1)).predicted_mean[-1]
        assert got == pytest.approx(ref, abs=1e-5)


def test_tcn_na_serie_igual_a_tcn_na_janela(station):
    data = N.StationData(station, 6)
    torch.manual_seed(0)
    model = N.TCN(units=8, blocks=3, kernel=3, dropout=0.0)
    by_window = N.predict(model, data.tensors("val", model.R)[0])
    by_series = N.tcn_series_predict(model, data, "val", data.origins["val"], chunk=100)
    np.testing.assert_allclose(by_series, by_window, atol=1e-5)


def test_campo_receptivo_cabe_na_maior_janela():
    assert all(N.receptive_field(k, b) <= 168 for k, b in MAX_BLOCKS.items())


@pytest.mark.parametrize("arch", ["mlp", "lstm", "gru", "tcn"])
def test_treino_repetivel_com_a_mesma_semente(station, arch):
    data = N.StationData(station, 6)
    hp = {"units": 8, "dropout": 0.1, **({"kernel": 2, "blocks": 3} if arch == "tcn" else {"layers": 1})}
    runs = [N.train(data, arch, 24, 1e-3, seed=0, max_epochs=2, **hp)[1] for _ in range(2)]
    assert len(runs[0]) == 2 and np.isfinite(runs[0]).all()
    assert runs[0] == runs[1]


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    good, bad = rng.normal(0, 1, 2000), rng.normal(0, 2, 2000)
    stat, p = diebold_mariano(good, bad, 6)
    assert stat < 0 and p < 0.01                          # negativo: o primeiro erra menos
    assert diebold_mariano(bad, good, 6)[0] == pytest.approx(-stat)
    assert np.isnan(diebold_mariano(good, good, 6)[0])
