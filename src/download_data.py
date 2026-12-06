"""Baixa a altura da régua (gage height, pcode 00065) das três estações do
Red River of the North usadas por Atashi et al. (2022), direto da API
Water Data da USGS (endpoint "continuous", sucessor do NWIS IV).

Saída: data/raw/<estacao>.csv com as colunas time (UTC), value (ft),
approval_status e qualifier, sem nenhum tratamento.

Não sobrescreve arquivos existentes: os de data/raw/ são os usados no artigo, e o USGS
pode ter revisado os registros desde então. Para baixar de novo, use --sobrescrever.

Uso:  python src/download_data.py [--sobrescrever]
"""
import sys

import pandas as pd
from dataretrieval import waterdata

from config import RAW_DIR, RIVERS

STATIONS = {name: s["site"] for name, s in RIVERS["red"]["stations"].items()}
PARAM = "00065"  # gage height, ft
START, END = "2007-10-01", "2020-01-01"  # cobre nov/2007–dez/2019 com folga
CHUNK_YEARS = 2  # a API limita cada chamada a no máximo 3 anos


def chunks(start, end, years):
    a = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while a < end:
        b = min(a + pd.DateOffset(years=years), end)
        yield a, b
        a = b


def download_station(site):
    parts = []
    for a, b in chunks(START, END, CHUNK_YEARS):
        df, _ = waterdata.get_continuous(
            monitoring_location_id=f"USGS-{site}",
            parameter_code=PARAM,
            time=f"{a:%Y-%m-%dT%H:%M:%SZ}/{b:%Y-%m-%dT%H:%M:%SZ}",
            properties=["time", "value", "approval_status", "qualifier"],
        )
        print(f"  {a:%Y-%m-%d} a {b:%Y-%m-%d}: {len(df)} registros")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df = df.drop(columns=[c for c in ["geometry"] if c in df.columns])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    overwrite = "--sobrescrever" in sys.argv[1:]
    for name, site in STATIONS.items():
        if (RAW_DIR / f"{name}.csv").exists() and not overwrite:
            print(f"{name}: data/raw/{name}.csv já existe, mantido (use --sobrescrever para baixar de novo)")
            continue
        print(f"{name} (USGS-{site})")
        df = download_station(site)
        df.to_csv(RAW_DIR / f"{name}.csv", index=False)
        print(f"  total: {len(df)} | {df.time.min()} a {df.time.max()}")


if __name__ == "__main__":
    main()
