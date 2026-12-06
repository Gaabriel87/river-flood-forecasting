"""Pré-processamento: dados brutos (15 min / 1 h) → série horária limpa.

Passos, iguais aos descritos na Metodologia do artigo:
1. agregação horária e recorte do período do rio (config.py, UTC);
2. lacunas de até MAX_GAP_H horas: interpolação linear;
3. lacunas maiores: mantidas como NaN; dividem a série em segmentos contínuos;
4. rótulo do conjunto (train / val / test) pela divisão cronológica 70/15/15.

Telemetria da ANA (RIO=uruguai), passos a mais antes do passo 1, porque os dados
são brutos (não consistidos):
  * horário: DataHora está na hora legal de Brasília, com horário de verão até 2019
    (a hora de 00:00 some no início do verão); é convertida para UTC, e as horas
    ambíguas ou inexistentes da troca de horário são descartadas;
  * cota em cm → m;
  * leituras repetidas às 7 h e às 17 h (leitura de régua junto com a do sensor,
    às vezes com valores diferentes): a agregação horária usa a MEDIANA das leituras
    da hora, e não a média, para que uma leitura destoante não desloque o valor;
  * picos isolados: filtro de Hampel na série horária (janela de ±HAMPEL_H horas);
    um valor sai quando dista da mediana da janela mais que max(HAMPEL_MIN_M,
    HAMPEL_K · 1,4826 · MAD). Os valores removidos viram lacunas e seguem a regra
    das 8 horas.

Saídas (pastas do rio, ver config.py):
  data/processed/<estacao>_hourly.csv  colunas: time, level, interpolated, segment, split
  results/tables/gaps_<estacao>.csv    uma linha por lacuna (início, fim, horas, tratamento)
  results/tables/data_summary.csv      resumo por estação (Tabela 1 do artigo)

Uso:  python src/preprocess.py          (Red River)
      RIO=uruguai python src/preprocess.py
"""
import numpy as np
import pandas as pd

from config import END, MAX_GAP_H, PROC_DIR, RAW_DIR, SOURCE, START, STATIONS, TAB_DIR, UNIT, split_bounds

HAMPEL_H = 6
HAMPEL_K = 5
HAMPEL_MIN_M = 0.30


def load_raw(name):
    df = pd.read_csv(RAW_DIR / f"{name}.csv", usecols=["time", "value"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")["value"].sort_index()


def load_raw_ana(name):
    """Leituras de 15 min da telemetria da ANA, em m e UTC (data/raw/ana/<código>/*.csv)."""
    files = sorted((RAW_DIR / "ana" / STATIONS[name]["site"]).glob("*.csv"))
    df = pd.concat([pd.read_csv(f, usecols=["DataHora", "Nivel"]) for f in files], ignore_index=True)
    df["Nivel"] = pd.to_numeric(df["Nivel"], errors="coerce")
    df = df.dropna(subset=["Nivel"])
    local = pd.to_datetime(df["DataHora"]).dt.tz_localize(
        "America/Sao_Paulo", ambiguous="NaT", nonexistent="NaT")
    s = pd.Series(df["Nivel"].to_numpy() / 100.0, index=local.dt.tz_convert("UTC"))
    return s[s.index.notna()].sort_index()


def hampel(s):
    """Remove picos isolados; devolve a série limpa e o número de valores removidos."""
    w = 2 * HAMPEL_H + 1
    med = s.rolling(w, center=True, min_periods=HAMPEL_H + 1).median()
    mad = (s - med).abs().rolling(w, center=True, min_periods=HAMPEL_H + 1).median()
    lim = np.maximum(HAMPEL_MIN_M, HAMPEL_K * 1.4826 * mad)
    out = (s - med).abs() > lim
    return s.mask(out), int(out.sum())


def hourly_series(name):
    """Série horária no período de estudo e informações da limpeza."""
    if SOURCE == "ana":
        raw = load_raw_ana(name)
        dup = int(raw.index.duplicated().sum())
        hourly = raw.resample("1h").median()
        hourly = hourly.reindex(pd.date_range(START, END, freq="h", name="time"))
        hourly, spikes = hampel(hourly)
        return hourly, {"duplicated_readings": dup, "spikes_removed": spikes}
    hourly = load_raw(name).resample("1h").mean()
    return hourly.reindex(pd.date_range(START, END, freq="h", name="time")), {}


def gap_runs(isna):
    """Lista (início, fim, tamanho) de cada sequência de NaN."""
    grp = (isna != isna.shift()).cumsum()
    runs = []
    for _, block in isna[isna].groupby(grp[isna]):
        runs.append((block.index[0], block.index[-1], len(block)))
    return runs


def process(name):
    hourly, cleaning = hourly_series(name)

    isna = hourly.isna()
    runs = gap_runs(isna)
    short = np.zeros(len(hourly), dtype=bool)
    for a, b, n in runs:
        if n <= MAX_GAP_H:
            short[hourly.index.get_indexer([a])[0]: hourly.index.get_indexer([b])[0] + 1] = True

    # interpola só dentro das lacunas curtas (limit_area evita extrapolar nas bordas)
    interp = hourly.interpolate(method="time", limit_area="inside")
    short &= interp.notna().to_numpy()  # lacuna curta na borda do período fica sem valor
    level = hourly.copy()
    level[short] = interp[short]

    # segmentos contínuos: novo id após cada trecho ainda faltante
    missing = level.isna()
    segment = (missing != missing.shift()).cumsum()
    segment = segment.where(~missing)
    segment = pd.Series(pd.factorize(segment)[0], index=level.index).where(~missing)

    train_end, val_end = split_bounds()
    split = pd.Series("test", index=level.index)
    split[level.index <= val_end] = "val"
    split[level.index <= train_end] = "train"

    out = pd.DataFrame({
        "level": level.round(3),
        "interpolated": short,
        "segment": segment.astype("Int64"),
        "split": split,
    })
    out.to_csv(PROC_DIR / f"{name}_hourly.csv", index_label="time")

    gaps = pd.DataFrame(runs, columns=["start", "end", "hours"])
    gaps["treatment"] = np.where(gaps["hours"] <= MAX_GAP_H, "interpolated", "removed")
    gaps.to_csv(TAB_DIR / f"gaps_{name}.csv", index=False)

    lvl = out["level"]
    return {
        "station": STATIONS[name]["label"],
        "site": STATIONS[name]["site"],
        "hours_total": len(out),
        **cleaning,
        "missing_raw_pct": round(100 * isna.mean(), 1),
        "gaps_interpolated": int((gaps["hours"] <= MAX_GAP_H).sum()),
        "hours_interpolated": int(short.sum()),
        "gaps_removed": int((gaps["hours"] > MAX_GAP_H).sum()),
        "hours_removed": int(missing.sum()),
        "segments": int(out["segment"].nunique()),
        f"min_{UNIT}": round(lvl.min(), 2),
        f"max_{UNIT}": round(lvl.max(), 2),
        "max_time": lvl.idxmax(),
        "train_hours_valid": int(lvl[out["split"] == "train"].notna().sum()),
        "val_hours_valid": int(lvl[out["split"] == "val"].notna().sum()),
        "test_hours_valid": int(lvl[out["split"] == "test"].notna().sum()),
    }


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rows = [process(name) for name in STATIONS]
    summary = pd.DataFrame(rows)
    summary.to_csv(TAB_DIR / "data_summary.csv", index=False)
    train_end, val_end = split_bounds()
    print(f"treino até {train_end} | validação até {val_end}")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
