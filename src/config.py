"""Configurações compartilhadas por todos os scripts do experimento.

O rio é escolhido pela variável de ambiente RIO:
  RIO=red      Red River of the North, EUA (padrão; replicação de Atashi et al., 2022)
  RIO=uruguai  Rio Uruguai, RS (extensão com dados da ANA)

Cada rio grava em suas próprias pastas; o Red River mantém as pastas originais.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RIVER = os.environ.get("RIO") or "red"

RIVERS = {
    "red": {
        "label": "Red River of the North",
        "source": "usgs",
        "unit": "ft",
        # Ordem de montante para jusante (sentido do escoamento, sul → norte)
        "stations": {
            "grand_forks": {"site": "05082500", "label": "Grand Forks"},
            "drayton": {"site": "05092000", "label": "Drayton"},
            "pembina": {"site": "05102490", "label": "Pembina"},
        },
        # Período de estudo (UTC), igual ao do artigo-base
        "start": "2007-11-01 00:00",
        "end": "2019-12-31 23:00",
        "subdir": "",
    },
    "uruguai": {
        "label": "Rio Uruguai",
        "source": "ana",
        "unit": "m",
        # Ordem de montante para jusante (fronteira RS–Argentina, norte → sul)
        "stations": {
            "sao_borja": {"site": "75780000", "label": "São Borja"},
            "itaqui": {"site": "75900000", "label": "Itaqui"},
            "uruguaiana": {"site": "77150000", "label": "Uruguaiana"},
        },
        # Dez anos com cobertura alta nas três estações e cheias no treino e no teste
        "start": "2015-01-01 00:00",
        "end": "2024-12-31 23:00",
        "subdir": "uruguai",
    },
}
if RIVER not in RIVERS:
    raise ValueError(f"RIO={RIVER!r} desconhecido; use um de {list(RIVERS)}")
_R = RIVERS[RIVER]

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed" / _R["subdir"]
FIG_DIR = ROOT / "results" / "figures" / _R["subdir"]
TAB_DIR = ROOT / "results" / "tables" / _R["subdir"]
PRED_DIR = ROOT / "results" / "predictions" / _R["subdir"]
OPT_DIR = ROOT / "results" / "optuna" / _R["subdir"]
LOG_DIR = ROOT / "results" / "logs" / _R["subdir"]

RIVER_LABEL = _R["label"]
SOURCE = _R["source"]
UNIT = _R["unit"]
STATIONS = _R["stations"]
FOCUS_STATION = list(STATIONS)[-1]  # a mais a jusante, foco do alerta (Pembina no Red River)
START = pd.Timestamp(_R["start"], tz="UTC")
END = pd.Timestamp(_R["end"], tz="UTC")

MAX_GAP_H = 8  # lacunas de até 8 h são interpoladas; maiores dividem a série

# Divisão cronológica 70/15/15 sobre o índice horário completo do período
SPLIT_FRACS = (0.70, 0.15, 0.15)


def split_bounds():
    """Retorna (fim_treino, fim_validação) como os últimos instantes de cada conjunto."""
    idx = pd.date_range(START, END, freq="h")
    n = len(idx)
    a = int(n * SPLIT_FRACS[0])
    b = int(n * (SPLIT_FRACS[0] + SPLIT_FRACS[1]))
    return idx[a - 1], idx[b - 1]


HORIZONS_H = [6, 12, 24, 72, 168]
SEEDS = [0, 1, 2, 3, 4]
