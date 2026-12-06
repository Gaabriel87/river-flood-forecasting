"""SARIMA / regressão harmônica dinâmica (ARIMA(p,1,q) + termos de Fourier anuais).

Decisões (seção 3.6.2 do artigo, a partir da análise das séries no treino):
  * d = 1 (ADF/KPSS na 1ª diferença);
  * sem sazonalidade diária (força sazonal nula com período de 24 h);
  * sazonalidade anual por K pares de Fourier com período 8.766 h, como regressores;
  * busca em duas etapas pelo AIC no treino: p ∈ {1, 2, 3, 4, 6, 8} (PACF da 1ª diferença) ×
    q ∈ {0, 1, 2} sem Fourier; depois K ∈ {1, 2, 3} com o melhor (p, q); ajustes que não
    convergem são descartados; estacionariedade e invertibilidade impostas;
  * um SARIMA(p,1,q)(1,0,1)24 com as ordens escolhidas é ajustado para comparação.

Ajuste só no treino. Para validação e teste, o filtro de Kalman roda sobre a série
inteira com os parâmetros fixos: a previsão a partir da origem t usa apenas dados até t.
A previsão h passos à frente é ŷ(t+h|t) = Z·T^h·a(t|t) + x(t+h)·β, calculada para
todas as origens de uma vez a partir dos estados filtrados.

Uso:
  python src/sarima.py bench            (tempo de um ajuste)
  python src/sarima.py select [estação] (busca de ordens pelo AIC → results/tables/sarima_selection_<estação>.csv)
  python src/sarima.py forecast         (previsões val/teste com as ordens escolhidas)
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from common import HORIZONS_H, STATIONS, load_station, prediction_frame, sample_origins, save_predictions
from config import FOCUS_STATION, TAB_DIR

warnings.filterwarnings("ignore")
PERIOD_Y = 8766.0
P_GRID = [1, 2, 3, 4, 6, 8]
Q_GRID = [0, 1, 2]
K_GRID = [1, 2, 3]


def fourier(n, K, offset=0):
    if K == 0:
        return None
    t = np.arange(offset, offset + n, dtype=float)
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / PERIOD_Y), np.cos(2 * np.pi * k * t / PERIOD_Y)]
    return np.column_stack(cols)


def build(y, p, q, K, seasonal=False):
    return SARIMAX(y, exog=fourier(len(y), K), order=(p, 1, q),
                   seasonal_order=(1, 0, 1, 24) if seasonal else (0, 0, 0, 0),
                   trend="n", enforce_stationarity=True, enforce_invertibility=True)


def fit(y, p, q, K, seasonal=False):
    t0 = time.time()
    res = build(y, p, q, K, seasonal).fit(disp=False, maxiter=200)
    return res, time.time() - t0


def train_series(df):
    """Série do treino com NaN nas lacunas longas (o filtro de Kalman as trata como faltantes)."""
    return df.loc[df["split"] == "train", "level"].to_numpy()


def filter_full(params, df, p, q, K, seasonal):
    """Roda o filtro de Kalman na série inteira com parâmetros fixos (estimados no treino)."""
    y = df["level"].to_numpy()
    mod = build(y, p, q, K, seasonal)
    rf = mod.filter(np.asarray(params))
    pick = lambda m: m[:, :, 0] if m.ndim == 3 else m
    return {"a": rf.filter_results.filtered_state, "Z": pick(mod.ssm["design"]),
            "T": pick(mod.ssm["transition"]), "oi": mod.ssm["obs_intercept"]}


def forecast_from(filt, origins, h):
    """ŷ(t+h|t) = Z·T^h·a(t|t) + x(t+h)·β para todas as origens."""
    Th = np.linalg.matrix_power(filt["T"], h)
    yhat = (filt["Z"] @ Th @ filt["a"][:, origins]).ravel()
    oi = filt["oi"]
    if oi.ndim == 2 and oi.shape[1] > 1:                       # regressão de Fourier
        yhat = yhat + oi[0, origins + h]
    return yhat


def forecast_all(res_train, df, p, q, K, seasonal, origins, h):
    return forecast_from(filter_full(res_train.params, df, p, q, K, seasonal), origins, h)


def select(name=None):
    """Busca das ordens pelo AIC no treino de uma estação (ou de todas)."""
    names = [name] if name else list(STATIONS)
    for name in names:
        df = load_station(name)
        y = train_series(df)
        rows = []
        def run(p, q, K, seasonal=False):
            try:
                res, sec = fit(y, p, q, K, seasonal)
                aic, ok, params = res.aic, bool(res.mle_retvals.get("converged")), res.params.tolist()
            except Exception:  # registra a falha e segue
                aic, ok, sec, params = np.nan, False, np.nan, None
            row = {"station": name, "p": p, "q": q, "K": K, "seasonal24": seasonal,
                   "aic": aic, "converged": ok, "seconds": sec, "params": json.dumps(params)}
            rows.append(row)
            print(f"[{name}] ARIMA({p},1,{q}) K={K} s24={seasonal}: AIC={aic:.1f} ({sec:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(TAB_DIR / f"sarima_selection_{name}.csv", index=False)
            return row
        for p in P_GRID:
            for q in Q_GRID:
                run(p, q, 0)
        ok = [r for r in rows if r["converged"] and np.isfinite(r["aic"])]
        best = min(ok, key=lambda r: r["aic"])
        for K in K_GRID:
            run(best["p"], best["q"], K)
        ok = [r for r in rows if r["converged"] and np.isfinite(r["aic"])]
        best = min(ok, key=lambda r: r["aic"])
        run(best["p"], best["q"], best["K"], seasonal=True)


def forecast():
    """Previsões de validação e teste com o modelo de menor AIC de cada estação."""
    out, chosen = [], []
    for name in STATIONS:
        sel = pd.read_csv(TAB_DIR / f"sarima_selection_{name}.csv")
        sel = sel[sel["converged"] & sel["aic"].notna()]
        best = sel.loc[sel["aic"].idxmin()]
        chosen.append(best.drop("params"))
        p, q, K, s24 = int(best.p), int(best.q), int(best.K), bool(best.seasonal24)
        df = load_station(name)
        filt = filter_full(json.loads(best.params), df, p, q, K, s24)
        for split in ("val", "test"):
            for h in HORIZONS_H:
                t = sample_origins(df, h, split)
                out.append(prediction_frame(df, name, split, h, t, forecast_from(filt, t, h)))
        print(f"{name}: ARIMA({p},1,{q}) K={K} s24={s24} AIC={best.aic:.1f}", flush=True)
    pd.DataFrame(chosen).to_csv(TAB_DIR / "sarima_chosen.csv", index=False)
    save_predictions("sarima", out)


def bench():
    df = load_station(FOCUS_STATION)
    y = train_series(df)
    for p, q, K in [(2, 1, 0), (8, 2, 0), (2, 1, 3)]:
        res, sec = fit(y, p, q, K)
        print(f"ARIMA({p},1,{q}) K={K}: {sec:.1f} s, AIC={res.aic:.1f}, n={len(y)}")
    # conferência da fórmula vetorizada contra o get_forecast do statsmodels
    p, q, K = 2, 1, 3
    res, _ = fit(y, p, q, K)
    o = sample_origins(df, 24, "val")[[0, 500]]
    fast = forecast_all(res, df, p, q, K, False, o, 24)
    full = df["level"].to_numpy()
    for i, t in enumerate(o):
        r = build(full[: t + 1], p, q, K).filter(res.params)
        ref = r.get_forecast(24, exog=fourier(24, K, offset=t + 1)).predicted_mean[-1]
        print(f"origem {t}: vetorizado={fast[i]:.4f}  statsmodels={ref:.4f}")


if __name__ == "__main__":
    commands = {"bench": bench, "select": select, "forecast": forecast}
    args = sys.argv[1:] or ["bench"]
    if args[0] not in commands or (args[0] == "select" and set(args[1:]) - set(STATIONS)):
        sys.exit(f"uso: python src/sarima.py bench | select [{' | '.join(STATIONS)}] | forecast")
    commands[args[0]](*args[1:])
