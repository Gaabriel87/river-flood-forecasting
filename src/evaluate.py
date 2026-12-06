"""Avaliação das previsões salvas em results/predictions/*.parquet.

Calcula RMSE, MAE e NSE por modelo, estação e horizonte, no conjunto todo e só nas
horas de cheia (nível observado acima do percentil 95 do treino da estação).
Modelos com várias sementes (coluna `seed`) têm a métrica calculada por semente e
resumida como média ± desvio.

Por padrão avalia só a VALIDAÇÃO. O teste é avaliado uma única vez, no final:
  python src/evaluate.py            → results/tables/metrics_val.csv
  python src/evaluate.py test       → results/tables/metrics_test.csv
"""
import sys

import pandas as pd

from common import PRED_DIR, STATIONS, load_station, metrics, train_peak_threshold
from config import TAB_DIR


def split_arg():
    """Conjunto pedido na linha de comando: validação por padrão."""
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    if split not in ("val", "test"):
        sys.exit(f"conjunto {split!r} desconhecido; use val ou test")
    return split


def evaluate(split):
    thr = {name: train_peak_threshold(load_station(name)) for name in STATIONS}
    rows = []
    paths = [p for p in sorted(PRED_DIR.glob("*.parquet")) if not p.name.startswith("_")]  # "_" = parte temporária
    if not paths:
        sys.exit(f"nenhuma previsão em {PRED_DIR}; rode antes os modelos (p.ex. python src/random_walk.py)")
    for path in paths:
        model = path.stem
        pred = pd.read_parquet(path)
        pred = pred[pred["split"] == split]
        if "seed" not in pred:
            pred = pred.assign(seed=0)
        for (station, h, seed), g in pred.groupby(["station", "horizon", "seed"]):
            peak = g[g["y_true"] > thr[station]]
            m_all, m_pk = metrics(g["y_true"], g["y_pred"]), metrics(peak["y_true"], peak["y_pred"])
            rows.append({"model": model, "station": station, "horizon": h, "seed": seed,
                         **m_all, **{f"peak_{k}": v for k, v in m_pk.items()}})
    per_seed = pd.DataFrame(rows)
    keys = ["model", "station", "horizon"]
    agg = per_seed.groupby(keys).agg(
        n=("n", "first"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
        nse=("nse", "mean"), peak_n=("peak_n", "first"), peak_rmse=("peak_rmse", "mean"),
        peak_mae=("peak_mae", "mean"), seeds=("seed", "nunique")).reset_index()
    # ganho sobre o random walk (skill score do RMSE)
    base = agg[agg["model"] == "random_walk"].set_index(["station", "horizon"])["rmse"]
    agg["skill_vs_rw"] = 1 - agg["rmse"] / agg.set_index(["station", "horizon"]).index.map(base)
    agg.to_csv(TAB_DIR / f"metrics_{split}.csv", index=False)
    per_seed.to_csv(TAB_DIR / f"metrics_{split}_per_seed.csv", index=False)
    return agg


if __name__ == "__main__":
    split = split_arg()
    pd.set_option("display.width", 200)
    out = evaluate(split)
    print(out.pivot_table(index=["station", "model"], columns="horizon", values="rmse").round(3))
