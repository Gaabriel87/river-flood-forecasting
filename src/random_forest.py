"""Random Forest com defasagens da série (seção 3.6.3 do artigo).

* Entrada: os L níveis mais recentes, de y(t − L + 1) até y(t).
* Alvo: a variação y(t + h) − y(t); a previsão é y(t) + variação prevista. Árvores não
  extrapolam além dos valores vistos no treino, e prever a variação evita esse limite.
* Previsão direta: um modelo por estação e horizonte.
* Busca em grade na VALIDAÇÃO: L ∈ {6, 12, 24, 72, 168}, profundidade ∈ {10, 20, sem limite},
  nº de árvores ∈ {100, 300}. Cada combinação de L e profundidade é ajustada uma vez com
  300 árvores; a opção de 100 árvores usa as 100 primeiras árvores desse mesmo ajuste.
* Treino com uma origem a cada STRIDE horas (amostras vizinhas são quase idênticas).
* max_features = 1/3 das variáveis, recomendação usual para regressão (Breiman, 2001).

Saídas: results/predictions/random_forest.parquet, results/tables/rf_grid.csv

Uso:
  python src/random_forest.py [estacao ...]   (grade e previsões; sem argumento, todas as estações)
  python src/random_forest.py merge           (junta as estações)
  python src/random_forest.py bench           (tempo de um ajuste)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from common import HORIZONS_H, STATIONS, load_station, metrics, prediction_frame, sample_origins, save_predictions
from config import FOCUS_STATION, PRED_DIR, TAB_DIR

LAGS = [int(v) for v in os.environ.get("RF_LAGS", "6,12,24,72,168").split(",")]
DEPTHS = [10, 20, None]
TREES = [100, 300]
STRIDE = 3
SEED = 0


def lag_matrix(y, origins, L):
    """Linha i = y[origens[i] − L + 1 … origens[i]] (do mais antigo ao mais recente)."""
    idx = origins[:, None] + np.arange(-L + 1, 1)[None, :]
    return y[idx]


def predict_trees(rf, X, n_trees):
    return np.mean([t.predict(X) for t in rf.estimators_[:n_trees]], axis=0)


def part_path(name):
    return PRED_DIR / f"_rf_{name}.parquet"


def run_station(name, horizons=HORIZONS_H):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df = load_station(name)
    y = df["level"].to_numpy()
    grid_rows, preds = [], []
    for h in horizons:
        tr = sample_origins(df, h, "train")[::STRIDE]
        va = sample_origins(df, h, "val")
        te = sample_origins(df, h, "test")
        best = None
        for L in LAGS:
            Xtr, Xva = lag_matrix(y, tr, L), lag_matrix(y, va, L)
            dtr = y[tr + h] - y[tr]
            for depth in DEPTHS:
                t0 = time.time()
                rf = RandomForestRegressor(n_estimators=max(TREES), max_depth=depth, max_features=1 / 3,
                                           min_samples_leaf=1, n_jobs=-1, random_state=SEED).fit(Xtr, dtr)
                sec = time.time() - t0
                for n_trees in TREES:
                    yhat = y[va] + predict_trees(rf, Xva, n_trees)
                    m = metrics(y[va + h], yhat)
                    row = {"station": name, "horizon": h, "lags": L, "max_depth": depth or 0,
                           "n_trees": n_trees, "val_rmse": m["rmse"], "val_mae": m["mae"],
                           "val_nse": m["nse"], "fit_seconds": sec, "n_train": len(tr)}
                    grid_rows.append(row)
                    print(f"[{name} h={h}] L={L} depth={depth} trees={n_trees}: RMSE={m['rmse']:.4f} ({sec:.0f} s)", flush=True)
                    if best is None or m["rmse"] < best[0]["val_rmse"]:
                        best = (row, rf, L, n_trees)
        row, rf, L, n_trees = best
        for split, o in (("val", va), ("test", te)):
            yhat = y[o] + predict_trees(rf, lag_matrix(y, o, L), n_trees)
            preds.append(prediction_frame(df, name, split, h, o, yhat))
        print(f"[{name} h={h}] ESCOLHIDO: L={L} depth={row['max_depth']} trees={n_trees} RMSE val={row['val_rmse']:.4f}", flush=True)
        pd.DataFrame(grid_rows).to_csv(TAB_DIR / f"rf_grid_{name}.csv", index=False)
        pd.concat(preds).to_parquet(part_path(name), index=False)


def merge():
    """Junta as previsões de cada estação em results/predictions/random_forest.parquet."""
    missing = [n for n in STATIONS if not part_path(n).exists()]
    if missing:
        sys.exit(f"faltam as previsões de {missing}; rode: python src/random_forest.py {' '.join(missing)}")
    grid = pd.concat([pd.read_csv(TAB_DIR / f"rf_grid_{n}.csv") for n in STATIONS])
    grid.to_csv(TAB_DIR / "rf_grid.csv", index=False)
    paths = sorted(part_path(n) for n in STATIONS)
    save_predictions("random_forest", [pd.read_parquet(p) for p in paths])
    for p in paths:  # só apaga as partes depois de tudo salvo
        p.unlink()


def bench():
    df = load_station(FOCUS_STATION)
    y = df["level"].to_numpy()
    tr = sample_origins(df, 24, "train")[::STRIDE]
    X, d = lag_matrix(y, tr, 168), y[tr + 24] - y[tr]
    for depth in (10, None):
        t0 = time.time()
        RandomForestRegressor(n_estimators=300, max_depth=depth, max_features=1 / 3, n_jobs=-1,
                              random_state=SEED).fit(X, d)
        print(f"n={len(tr)} L=168 depth={depth} 300 árvores: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["bench"]:
        bench()
    elif args == ["merge"]:
        merge()
    else:
        for name in args or list(STATIONS):
            run_station(name)
