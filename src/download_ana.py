"""Baixa a telemetria da ANA (cota a cada 15 min) pelo serviço público ServiceANA.asmx.

O serviço não exige cadastro, mas bloqueia consultas em paralelo: as requisições são
feitas uma de cada vez, mês a mês. Cada mês vira um CSV em data/raw/ana/<código>/;
meses já baixados são pulados, então o script pode ser interrompido e retomado.

Uso:
  python src/download_ana.py 39540550 39560000 39590000 --inicio 2015-01 --fim 2026-10
"""
import argparse
import re
import time
import urllib.request

import pandas as pd

from config import ROOT

URL = ("https://telemetriaws1.ana.gov.br/ServiceANA.asmx/DadosHidrometeorologicos"
       "?codEstacao={cod}&dataInicio={ini}&dataFim={fim}")
RAW = ROOT / "data" / "raw" / "ana"
CAMPOS = ["DataHora", "Nivel", "Chuva", "Vazao"]


def baixar_mes(cod, mes):
    ini = mes.strftime("%d/%m/%Y")
    fim = (mes + pd.offsets.MonthEnd(0)).strftime("%d/%m/%Y")
    for tentativa in range(5):
        try:
            with urllib.request.urlopen(URL.format(cod=cod, ini=ini, fim=fim), timeout=180) as r:
                xml = r.read().decode("utf-8", errors="replace")
            break
        except Exception as e:
            print(f"  {cod} {mes:%Y-%m}: erro {e!r}, tentativa {tentativa + 1}", flush=True)
            time.sleep(10 * (tentativa + 1))
    else:
        raise RuntimeError(f"falha ao baixar {cod} {mes:%Y-%m}")
    linhas = []
    for bloco in re.findall(r"<DadosHidrometereologicos[^>]*>(.*?)</DadosHidrometereologicos>", xml, re.S):
        linha = {}
        for c in CAMPOS:
            m = re.search(rf"<{c}>(.*?)</{c}>", bloco, re.S)
            linha[c] = m.group(1).strip() if m else None
        linhas.append(linha)
    return pd.DataFrame(linhas, columns=CAMPOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codigos", nargs="+")
    ap.add_argument("--inicio", default="2015-01")
    ap.add_argument("--fim", default=pd.Timestamp.today().strftime("%Y-%m"))
    a = ap.parse_args()
    meses = pd.date_range(a.inicio, a.fim, freq="MS")
    for cod in a.codigos:
        pasta = RAW / cod
        pasta.mkdir(parents=True, exist_ok=True)
        for mes in meses:
            arq = pasta / f"{mes:%Y-%m}.csv"
            if arq.exists():
                continue
            df = baixar_mes(cod, mes)
            df.to_csv(arq, index=False)
            print(f"{cod} {mes:%Y-%m}: {len(df)} registros", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
