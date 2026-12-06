"""Funções compartilhadas por todos os modelos: dados, conjunto de avaliação e métricas.

Conjunto de avaliação comum
---------------------------
Para que todos os modelos sejam comparados exatamente nos mesmos pontos, um par
(origem t, alvo t + h) só entra na avaliação se a janela de entrada mais longa
usada no estudo (L_MAX = 168 h, de t − 167 até t) e o alvo t + h estiverem:
  * no mesmo segmento contínuo (nenhuma lacuna removida no meio), e
  * no mesmo conjunto (treino, validação ou teste).
Assim nenhuma janela cruza lacunas ou fronteiras entre conjuntos, como descrito
na Metodologia do artigo.
"""
import numpy as np
import pandas as pd

from config import HORIZONS_H, PRED_DIR, PROC_DIR, STATIONS

L_MAX = 168


def load_station(name):
    """Série horária processada (índice horário completo, NaN nas lacunas longas)."""
    df = pd.read_csv(PROC_DIR / f"{name}_hourly.csv", parse_dates=["time"], index_col="time")
    df["segment"] = df["segment"].astype("float")
    return df


def sample_origins(df, h, split, lookback=L_MAX):
    """Posições inteiras t (origens) válidas para o horizonte h no conjunto `split`.

    Válida = todas as horas de t − lookback + 1 até t + h existem, pertencem ao
    mesmo segmento e ao mesmo conjunto.
    """
    seg = df["segment"].to_numpy()
    spl = df["split"].to_numpy()
    n = len(df)
    t = np.arange(lookback - 1, n - h)
    first = t - lookback + 1
    last = t + h
    same_seg = (seg[first] == seg[last]) & ~np.isnan(seg[first])
    # segmento contínuo e sem NaN entre first e last <=> mesmo id nas pontas
    # (ids são crescentes e só mudam depois de uma lacuna)
    same_split = (spl[first] == split) & (spl[last] == split)
    return t[same_seg & same_split]


def train_peak_threshold(df, q=0.95):
    """Limiar de cheia: percentil 95 do nível no treino da estação."""
    return float(df.loc[df["split"] == "train", "level"].quantile(q))


def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if len(y) == 0:  # p.ex. nenhuma hora de cheia no conjunto
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "nse": np.nan}
    err = y - yhat
    sse = np.sum(err ** 2)
    return {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "nse": float(1 - sse / np.sum((y - y.mean()) ** 2)),
    }


def save_predictions(model, rows):
    """rows: lista de DataFrames com colunas station, split, horizon, origin, target, y_true, y_pred[, seed]."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(PRED_DIR / f"{model}.parquet", index=False)
    return out


def prediction_frame(df, name, split, h, origins, y_pred, **extra):
    idx = df.index
    return pd.DataFrame({
        "station": name, "split": split, "horizon": h,
        "origin": idx[origins], "target": idx[origins + h],
        "y_true": df["level"].to_numpy()[origins + h], "y_pred": np.asarray(y_pred, float),
        **extra,
    })


__all__ = ["L_MAX", "HORIZONS_H", "STATIONS", "load_station", "sample_origins", "train_peak_threshold",
           "metrics", "save_predictions", "prediction_frame", "PRED_DIR"]
