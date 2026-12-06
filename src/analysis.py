"""Análise exploratória das séries (seção "Análise exploratória" do artigo).

Todas as estatísticas que orientam decisões de modelagem usam só o conjunto de
treino, para que nenhuma escolha dependa da validação ou do teste.

Saídas em results/figures e results/tables:
  fig_series.png          série completa das 3 estações com a divisão treino/val/teste
  fig_stl_daily.png       decomposição STL das médias diárias (período anual)
  fig_acf_pacf.png        ACF e PACF horárias (nível e 1ª diferença)
  fig_ccf.png             correlação cruzada entre estações (1ª diferença)
  descriptive.csv         estatísticas descritivas por estação e conjunto
  seasonality_strength.csv força da sazonalidade diária (24 h) e anual (365 d)
  stationarity.csv        testes ADF e KPSS
  acf_pacf_summary.csv    defasagens relevantes para SARIMA e janela L
  ccf_summary.csv         defasagem de máxima correlação entre estações

Uso:  python src/analysis.py          (Red River)
      RIO=uruguai python src/analysis.py
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, ccf, kpss, pacf

from config import FIG_DIR, PROC_DIR, STATIONS, TAB_DIR, UNIT, split_bounds

warnings.simplefilter("ignore", InterpolationWarning)

NLAGS = 200
# cores por posição na cadeia (montante, meio, jusante), as mesmas para qualquer rio
COLORS = dict(zip(STATIONS, ["#1f77b4", "#2ca02c", "#d62728"]))
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    df = pd.read_csv(PROC_DIR / f"{name}_hourly.csv", parse_dates=["time"], index_col="time")
    return df


def longest_segment(df):
    seg = df["segment"].dropna()
    best = seg.value_counts().idxmax()
    return df.loc[df["segment"] == best, "level"]


def seasonal_strength(res):
    """F_s = max(0, 1 − Var(R) / Var(S + R)), Wang, Smith e Hyndman (2006)."""
    return max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid))


def trend_strength(res):
    return max(0.0, 1 - np.var(res.resid) / np.var(res.trend + res.resid))


def fig_series(data):
    train_end, val_end = split_bounds()
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for ax, (name, df) in zip(axes, data.items()):
        ax.plot(df.index, df["level"], lw=0.5, color=COLORS[name])
        ax.axvspan(df.index[0], train_end, color="0.92", zorder=0)
        ax.axvspan(train_end, val_end, color="#fff3d6", zorder=0)
        ax.axvspan(val_end, df.index[-1], color="#e3f0e3", zorder=0)
        ax.set_ylabel(f"Nível ({UNIT})")
        ax.set_title(STATIONS[name]["label"], loc="left", fontsize=9)
    axes[0].text(0.30, 0.9, "treino", transform=axes[0].transAxes, fontsize=8)
    axes[0].text(0.77, 0.9, "validação", transform=axes[0].transAxes, fontsize=8)
    axes[0].text(0.90, 0.9, "teste", transform=axes[0].transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_series.png")
    plt.close(fig)


def descriptive(data):
    rows = []
    for name, df in data.items():
        for split in ["train", "val", "test", "all"]:
            s = df["level"] if split == "all" else df.loc[df["split"] == split, "level"]
            s = s.dropna()
            rows.append({
                "station": STATIONS[name]["label"], "split": split, "n_hours": len(s),
                "mean": s.mean(), "std": s.std(), "min": s.min(), "p05": s.quantile(.05),
                "median": s.median(), "p95": s.quantile(.95), "max": s.max(),
                "skew": s.skew(), "kurtosis": s.kurt(),
            })
    out = pd.DataFrame(rows).round(3)
    out.to_csv(TAB_DIR / "descriptive.csv", index=False)
    return out


def seasonality(data):
    rows, stl_daily = [], {}
    for name, df in data.items():
        train = df.loc[df["split"] == "train", "level"]
        # anual: médias diárias do treino; dias sem dado interpolados só para a STL
        daily = train.resample("1D").mean()
        daily_f = daily.interpolate(limit_area="inside").dropna()
        res_y = STL(daily_f, period=365, robust=True).fit()
        stl_daily[name] = res_y
        # diária: série horária do maior segmento contínuo do treino
        seg = longest_segment(df[df["split"] == "train"])
        res_d = STL(seg, period=24, robust=True).fit()
        rows.append({
            "station": STATIONS[name]["label"],
            "Fs_annual_daily_means": seasonal_strength(res_y),
            "Ft_annual_daily_means": trend_strength(res_y),
            "Fs_daily_hourly": seasonal_strength(res_d),
            f"daily_amplitude_{UNIT}": float(res_d.seasonal.groupby(res_d.seasonal.index.hour).mean().pipe(lambda s: s.max() - s.min())),
            "longest_train_segment_h": len(seg),
            "daily_days_interpolated": int(daily.isna().sum()),
        })
    out = pd.DataFrame(rows).round(3)
    out.to_csv(TAB_DIR / "seasonality_strength.csv", index=False)

    fig, axes = plt.subplots(4, 3, figsize=(11, 7), sharex="col")
    for j, (name, res) in enumerate(stl_daily.items()):
        for i, (comp, lab) in enumerate([(res.observed, "Observado"), (res.trend, "Tendência"),
                                         (res.seasonal, "Sazonal (365 d)"), (res.resid, "Resíduo")]):
            axes[i, j].plot(comp.index, comp, lw=0.6, color=COLORS[name])
            if j == 0:
                axes[i, j].set_ylabel(lab)
        axes[0, j].set_title(STATIONS[name]["label"], fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_stl_daily.png")
    plt.close(fig)
    return out


def stationarity(data):
    rows = []
    for name, df in data.items():
        seg = longest_segment(df[df["split"] == "train"])
        daily = df.loc[df["split"] == "train", "level"].resample("1D").mean().interpolate(limit_area="inside").dropna()
        variants = {
            "horária, nível": seg,
            "horária, 1ª diferença": seg.diff().dropna(),
            "diária, nível": daily,
            "diária, 1ª diferença": daily.diff().dropna(),
        }
        for label, x in variants.items():
            adf = adfuller(x.values, autolag="AIC", maxlag=48 if "horária" in label else 30)
            kp = kpss(x.values, regression="c", nlags="auto")
            rows.append({
                "station": STATIONS[name]["label"], "series": label, "n": len(x),
                "adf_stat": adf[0], "adf_p": adf[1], "adf_lags": adf[2],
                "kpss_stat": kp[0], "kpss_p": kp[1],
                "conclusion": ("estacionária" if adf[1] < .05 and kp[1] > .05 else
                               "não estacionária" if adf[1] >= .05 and kp[1] <= .05 else
                               "inconclusivo (ADF e KPSS rejeitam)" if adf[1] < .05 else
                               "inconclusivo (nenhum rejeita)"),
            })
    out = pd.DataFrame(rows)
    out[["adf_stat", "adf_p", "kpss_stat", "kpss_p"]] = out[["adf_stat", "adf_p", "kpss_stat", "kpss_p"]].round(4)
    out.to_csv(TAB_DIR / "stationarity.csv", index=False)
    return out


def last_significant(values, bound, start=1):
    idx = [k for k in range(start, len(values)) if abs(values[k]) > bound]
    return max(idx) if idx else 0


def acf_pacf(data):
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(11, 7))
    for j, (name, df) in enumerate(data.items()):
        seg = longest_segment(df[df["split"] == "train"])
        d1 = seg.diff().dropna()
        bound = 1.96 / np.sqrt(len(d1))
        a_lvl = acf(seg, nlags=NLAGS, fft=True)
        a_d1 = acf(d1, nlags=NLAGS, fft=True)
        p_d1 = pacf(d1, nlags=NLAGS, method="ywm")
        lags = np.arange(NLAGS + 1)
        for i, (vals, lab) in enumerate([(a_lvl, "ACF, nível"), (a_d1, "ACF, 1ª diferença"), (p_d1, "PACF, 1ª diferença")]):
            ax = axes[i, j]
            ax.fill_between(lags[1:], 0, vals[1:], step="mid", color=COLORS[name], lw=0)
            ax.axhline(0, color="k", lw=0.5)
            ax.axhspan(-bound, bound, color="0.85", zorder=0)
            for s in (24, 72, 168):
                ax.axvline(s, color="0.6", lw=0.5, ls=":")
            if j == 0:
                ax.set_ylabel(lab)
        axes[0, j].set_title(STATIONS[name]["label"], fontsize=9)
        axes[2, j].set_xlabel("Defasagem (h)")
        strong = 0.05  # limite prático: com n ~ 10⁴, quase toda defasagem passa da banda de 95%
        rows.append({
            "station": STATIONS[name]["label"], "n": len(d1), "bound95": round(bound, 4),
            "acf_level_lag24": a_lvl[24], "acf_level_lag168": a_lvl[168],
            "acf_level_lag200": a_lvl[200],
            "acf_d1_lag1": a_d1[1], "acf_d1_lag24": a_d1[24], "acf_d1_lag48": a_d1[48],
            "pacf_d1_lag1": p_d1[1], "pacf_d1_lag2": p_d1[2], "pacf_d1_lag3": p_d1[3],
            "pacf_d1_lag24": p_d1[24],
            "pacf_d1_last_above_0.05": last_significant(p_d1, strong),
            "pacf_d1_last_above_0.10": last_significant(p_d1, 0.10),
            "pacf_d1_first_below_bound": next((k for k in range(1, NLAGS + 1) if abs(p_d1[k]) < bound), None),
            "acf_d1_last_above_0.05": last_significant(a_d1, strong),
        })
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_acf_pacf.png")
    plt.close(fig)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(TAB_DIR / "acf_pacf_summary.csv", index=False)
    return out


def cross_correlation(data):
    names = list(STATIONS)
    pairs = [(names[0], names[1]), (names[1], names[2]), (names[0], names[2])]
    train = {n: data[n].loc[data[n]["split"] == "train", "level"].diff() for n in names}
    rows = []
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for up, down in pairs:
        both = pd.concat([train[up], train[down]], axis=1, keys=["up", "down"]).dropna()
        # ccf(down, up)[k] = corr(down_{t+k}, up_t): quanto o jusante responde k horas depois
        c = ccf(both["down"], both["up"], adjusted=False, nlags=241)[:241]
        k = int(np.argmax(c))
        rows.append({"upstream": STATIONS[up]["label"], "downstream": STATIONS[down]["label"],
                     "n": len(both), "lag_max_h": k, "corr_max": round(float(c[k]), 3),
                     "corr_lag0": round(float(c[0]), 3)})
        ax.plot(np.arange(len(c)), c, lw=1, label=f"{STATIONS[up]['label']} → {STATIONS[down]['label']}")
    ax.set_xlabel("Defasagem (h)")
    ax.set_ylabel("Correlação cruzada")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ccf.png")
    plt.close(fig)
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "ccf_summary.csv", index=False)
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    data = {name: load(name) for name in STATIONS}
    fig_series(data)
    pd.set_option("display.width", 200)
    for title, fn in [("Descritivas", descriptive), ("Sazonalidade", seasonality),
                      ("Estacionariedade", stationarity), ("ACF/PACF", acf_pacf),
                      ("Correlação cruzada", cross_correlation)]:
        print(f"\n== {title}")
        print(fn(data).to_string(index=False))


if __name__ == "__main__":
    main()
