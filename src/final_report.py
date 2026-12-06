"""Tabelas, testes e figuras da seção de Resultados.

Lê as previsões em results/predictions/*.parquet (todos os modelos já treinados) e gera,
para o conjunto pedido (validação por padrão; o teste só no fim):

  tables/results_<split>_rmse.csv       RMSE (média ± desvio entre sementes) por modelo e horizonte
  tables/results_<split>_nse.csv        NSE
  tables/results_<split>_peak_rmse.csv  RMSE só nas horas de cheia (> p95 do treino)
  tables/results_<split>_rmse_norm.csv  RMSE dividido pela amplitude (min-max) do treino
  tables/results_<split>_rmse_z.csv     RMSE dividido pelo desvio padrão do treino (z-score)
                                        (Atashi et al. não informam a unidade do RMSE; as duas
                                        escalas permitem comparar sob cada interpretação)
  tables/results_<split>_dm.csv         teste de Diebold–Mariano: melhor modelo × cada um dos outros
  tables/results_nn_cost.csv            parâmetros, épocas e tempo de treino das redes
  figures/fig_rmse_horizon_<split>.png  RMSE × horizonte por estação
  figures/fig_flood_<split>.png         observado × previsto na maior cheia do conjunto

Modelos com várias sementes: as métricas são calculadas por semente e resumidas como
média ± desvio; no teste de Diebold–Mariano e nas figuras de cheia usa-se a previsão média
das sementes em cada origem.

Uso:  python src/final_report.py [val|test]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import HORIZONS_H, PRED_DIR, STATIONS, load_station
from config import FIG_DIR, FOCUS_STATION, RIVER, TAB_DIR, UNIT
from evaluate import evaluate, split_arg

ORDER = ["random_walk", "sarima", "random_forest", "mlp", "lstm", "gru", "tcn"]
LABEL = {"random_walk": "Random Walk", "sarima": "SARIMA", "random_forest": "Random Forest",
         "mlp": "MLP", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN"}
# paleta categórica de referência (ordem fixa) + cinza para a referência ingênua
COLOR = {"random_walk": "#8a8984", "sarima": "#2a78d6", "random_forest": "#eb6834", "mlp": "#1baf7a",
         "lstm": "#eda100", "gru": "#e87ba4", "tcn": "#6250d6"}
MARKER = {"random_walk": "o", "sarima": "s", "random_forest": "^", "mlp": "D", "lstm": "v", "gru": "P", "tcn": "X"}
H_LABEL = {6: "6 h", 12: "12 h", 24: "1 dia", 72: "3 dias", 168: "1 semana"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6})


def load_predictions(split):
    """Previsões por modelo; com várias sementes, a média das sementes em cada origem."""
    out = {}
    for m in ORDER:
        p = PRED_DIR / f"{m}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df = df[df["split"] == split]
        if "seed" in df:
            df = df.groupby(["station", "horizon", "origin", "target"], as_index=False)[["y_true", "y_pred"]].mean()
        out[m] = df
    return out


def fmt(mean, sd):
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"


def wide_table(agg, value, sd=None):
    rows = []
    for (st, m), g in agg.groupby(["station", "model"]):
        g = g.set_index("horizon")
        row = {"station": STATIONS[st]["label"], "model": LABEL.get(m, m)}
        for h in HORIZONS_H:
            if h in g.index:
                row[H_LABEL[h]] = fmt(g.loc[h, value], g.loc[h, sd] if sd else np.nan)
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_o"] = t["model"].map({LABEL[m]: i for i, m in enumerate(ORDER)})
    return t.sort_values(["station", "_o"]).drop(columns="_o")


def diebold_mariano(e1, e2, h):
    """DM com perda quadrática, variância de Newey–West com h − 1 defasagens e correção
    de Harvey, Leybourne e Newbold (1997). Devolve (estatística, p bilateral)."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def dm_table(preds, agg):
    rows = []
    for st in STATIONS:
        for h in HORIZONS_H:
            sub = agg[(agg.station == st) & (agg.horizon == h)]
            if sub.empty:
                continue
            best = sub.loc[sub["rmse"].idxmin(), "model"]
            ref = preds[best].query("station == @st and horizon == @h").set_index("origin")
            for m, df in preds.items():
                if m == best:
                    continue
                other = df.query("station == @st and horizon == @h").set_index("origin")
                common = ref.index.intersection(other.index)
                e1 = (ref.loc[common, "y_true"] - ref.loc[common, "y_pred"]).to_numpy()
                e2 = (other.loc[common, "y_true"] - other.loc[common, "y_pred"]).to_numpy()
                stat, p = diebold_mariano(e1, e2, h)
                rows.append({"station": STATIONS[st]["label"], "horizon": h, "best": LABEL[best],
                             "versus": LABEL[m], "n": len(common), "dm_stat": stat, "p_value": p,
                             "significant_5pct": p < 0.05})
    return pd.DataFrame(rows)


def nn_cost():
    rows = []
    for m in ("mlp", "lstm", "gru", "tcn"):
        p = PRED_DIR / f"{m}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["station", "horizon", "seed", "split", "n_params", "epochs", "seconds"])
        df = df[df.split == "val"].drop_duplicates(["station", "horizon", "seed"])
        g = df.groupby("station").agg(n_params=("n_params", "first"), epochs_mean=("epochs", "mean"),
                                      seconds_mean=("seconds", "mean"), trainings=("seed", "size")).reset_index()
        g.insert(0, "model", LABEL[m])
        rows.append(g)
    return pd.concat(rows) if rows else pd.DataFrame()


def fig_rmse_horizon(agg, split):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
    for ax, st in zip(axes, STATIONS):
        for m in ORDER:
            g = agg[(agg.station == st) & (agg.model == m)].sort_values("horizon")
            if g.empty:
                continue
            ax.plot(g["horizon"], g["rmse"], color=COLOR[m], marker=MARKER[m], ms=5, lw=1.6, label=LABEL[m])
            if g["rmse_sd"].notna().any():
                ax.fill_between(g["horizon"], g["rmse"] - g["rmse_sd"], g["rmse"] + g["rmse_sd"], color=COLOR[m], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(HORIZONS_H, [H_LABEL[h] for h in HORIZONS_H], rotation=30)
        ax.minorticks_off()
        ax.set_title(STATIONS[st]["label"], loc="left", fontsize=9)
        ax.set_xlabel("Horizonte")
    axes[0].set_ylabel(f"RMSE ({UNIT}, escala log)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG_DIR / f"fig_rmse_horizon_{split}.png", bbox_inches="tight")
    plt.close(fig)


def fig_skill(agg, split):
    """Ganho sobre o random walk, 1 − RMSE/RMSE_RW, por horizonte."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    xs = np.arange(len(HORIZONS_H))
    for ax, st in zip(axes, STATIONS):
        for m in ORDER[1:]:
            g = agg[(agg.station == st) & (agg.model == m)].set_index("horizon").reindex(HORIZONS_H)
            if g["rmse"].isna().all():
                continue
            ax.plot(xs, 100 * g["skill_vs_rw"], color=COLOR[m], marker=MARKER[m], ms=5, lw=1.6, label=LABEL[m])
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(xs, [H_LABEL[h] for h in HORIZONS_H], rotation=30)
        ax.set_title(STATIONS[st]["label"], loc="left", fontsize=9)
        ax.set_xlabel("Horizonte")
    axes[0].set_ylabel("Redução do RMSE sobre o random walk (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG_DIR / f"fig_skill_{split}.png", bbox_inches="tight")
    plt.close(fig)


def fig_flood(preds, agg, split, station=FOCUS_STATION, horizons=(24, 168), days=60):
    """Observado × previsto em torno do maior nível do conjunto, na estação foco do alerta."""
    df = load_station(station)
    lvl = df.loc[df.split == split, "level"]
    peak = lvl.idxmax()
    win = (peak - pd.Timedelta(days=days // 2), peak + pd.Timedelta(days=days // 2))
    sub = agg[agg.station == station]
    fig, axes = plt.subplots(len(horizons), 1, figsize=(9, 3.0 * len(horizons)), sharex=True)
    for ax, h in zip(np.atleast_1d(axes), horizons):
        obs = df.loc[win[0]:win[1], "level"]
        ax.plot(obs.index, obs, color="#0b0b0b", lw=1.8, label="Observado")
        cands = sub[(sub.horizon == h) & (sub.model != "random_walk")]
        best_nn = cands[cands.model.isin(["mlp", "lstm", "gru", "tcn"])]
        show = ["random_walk", "sarima", "random_forest"]
        if not best_nn.empty:
            show.append(best_nn.loc[best_nn["rmse"].idxmin(), "model"])
        for m in show:
            if m not in preds:
                continue
            p = preds[m].query("station == @station and horizon == @h")
            p = p[(p.target >= win[0]) & (p.target <= win[1])].sort_values("target")
            ax.plot(p["target"], p["y_pred"], color=COLOR[m], lw=1.2, label=LABEL[m],
                    ls="--" if m == "random_walk" else "-")
        ax.set_title(f"Previsão {H_LABEL[h]} à frente", loc="left", fontsize=9)
        ax.set_ylabel(f"Nível ({UNIT})")
    seen = {}                                   # o melhor modelo neural pode mudar com o horizonte
    for ax in np.atleast_1d(axes):
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lb, hd)
    labels, handles = list(seen), list(seen.values())
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.savefig(FIG_DIR / f"fig_flood_{split}.png", bbox_inches="tight")
    plt.close(fig)
    return peak


def main(split="val"):
    agg = evaluate(split)
    agg = agg[agg.model.isin(ORDER)].copy()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lohi, sd = {}, {}
    for st in STATIONS:
        d = load_station(st)
        tr = d.loc[d.split == "train", "level"]
        lohi[st], sd[st] = tr.max() - tr.min(), tr.std()
    for col, scale in (("rmse_norm", lohi), ("rmse_z", sd)):
        agg[col] = agg["rmse"] / agg["station"].map(scale)
        agg[col + "_sd"] = agg["rmse_sd"] / agg["station"].map(scale)

    wide_table(agg, "rmse", "rmse_sd").to_csv(TAB_DIR / f"results_{split}_rmse.csv", index=False)
    wide_table(agg, "nse").to_csv(TAB_DIR / f"results_{split}_nse.csv", index=False)
    wide_table(agg, "peak_rmse").to_csv(TAB_DIR / f"results_{split}_peak_rmse.csv", index=False)
    wide_table(agg, "rmse_norm", "rmse_norm_sd").to_csv(TAB_DIR / f"results_{split}_rmse_norm.csv", index=False)
    wide_table(agg, "rmse_z", "rmse_z_sd").to_csv(TAB_DIR / f"results_{split}_rmse_z.csv", index=False)
    preds = load_predictions(split)
    dm = dm_table(preds, agg)
    if not dm.empty:
        dm.to_csv(TAB_DIR / f"results_{split}_dm.csv", index=False)
    cost = nn_cost()
    if not cost.empty:
        cost.to_csv(TAB_DIR / "results_nn_cost.csv", index=False)
    fig_rmse_horizon(agg, split)
    if not dm.empty:  # com um modelo só não há o que comparar
        fig_skill(agg, split)
    peak = fig_flood(preds, agg, split)

    pd.set_option("display.width", 220)
    print(wide_table(agg, "rmse", "rmse_sd").to_string(index=False))
    for col, name in (("rmse_norm", "min-max"), ("rmse_z", "z-score")):
        ref = " (Atashi et al., LSTM: Pembina 0,190 · Drayton 0,151 · Grand Forks 0,107)" if RIVER == "red" else ""
        print(f"\nRMSE a 1 semana na escala {name}{ref}:")
        print(agg[agg.horizon == 168].pivot_table(index="station", columns="model", values=col).round(3))
    if not dm.empty:
        print(f"\nDiebold–Mariano: {int(dm.significant_5pct.sum())} de {len(dm)} comparações significativas a 5%")
        print(dm.groupby(["station", "horizon"]).first()[["best"]].unstack("horizon"))
    print(f"\nMaior cheia de {STATIONS[FOCUS_STATION]['label']} no conjunto '{split}': {peak}")


if __name__ == "__main__":
    main(split_arg())
