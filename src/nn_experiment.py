"""Busca de hiperparâmetros (Optuna) e treino final das redes neurais.

Para cada rede e estação:
  1. busca: N_TRIALS tentativas do Optuna (amostrador TPE, poda pela mediana),
     minimizando o RMSE na validação no horizonte de SEARCH_H = 24 h; nas tentativas,
     até SEARCH_EPOCHS épocas com paciência SEARCH_PATIENCE;
  2. final: a melhor configuração é treinada em cada um dos 5 horizontes com 5 sementes,
     até 200 épocas com paciência 20, e as previsões de validação e teste são salvas.

Espaço de busca (Tabela 2 do artigo):
  L 72–168 h (passo de 24) · camadas 1–3 (MLP, LSTM, GRU) · unidades/filtros 32–128 ·
  kernel 2–5 e blocos 3–6 (TCN) · taxa de aprendizado 1e-4–1e-2 (log) · dropout 0–0,3.
  Na TCN a janela é o próprio campo receptivo R = 1 + 2(k − 1)(2^blocos − 1), e só entram
  combinações com R ≤ 168 h (a maior janela do estudo).

Retomável: o estudo fica em results/optuna/<rede>_<estacao>.db e cada treino final já
salvo é pulado. Uso:
  python src/nn_experiment.py <rede> <estacao>      (busca + final de um par)
  python src/nn_experiment.py run-all               (todos os pares, 3 em paralelo)
  python src/nn_experiment.py merge                 (junta as previsões por rede)
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import optuna
import pandas as pd

import nn as N
from common import HORIZONS_H, PRED_DIR, STATIONS, metrics, prediction_frame, save_predictions
from config import LOG_DIR, OPT_DIR, SEEDS, TAB_DIR

ARCHS = ["tcn", "gru", "lstm", "mlp"]          # da mais lenta para a mais rápida
N_TRIALS = 15
SEARCH_H = 24
SEARCH_EPOCHS = 40
SEARCH_PATIENCE = 8
PART_DIR = PRED_DIR / "nn_parts"
WORKERS = 3


MAX_BLOCKS = {k: max(b for b in range(3, 7) if N.receptive_field(k, b) <= 168) for k in range(2, 6)}


def space(trial, arch):
    hp = {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
          "dropout": trial.suggest_float("dropout", 0.0, 0.3),
          "units": trial.suggest_int("units", 32, 128, step=32)}
    if arch == "tcn":
        k = trial.suggest_int("kernel", 2, 5)
        hp["kernel"], hp["blocks"] = k, trial.suggest_int(f"blocks_k{k}", 3, MAX_BLOCKS[k])
        hp["L"] = N.receptive_field(k, hp["blocks"])
    else:
        hp["L"] = trial.suggest_int("L", 72, 168, step=24)
        hp["layers"] = trial.suggest_int("layers", 1, 3)
    return hp


def predict_split(model, data, arch, L, split):
    if arch == "tcn":
        return data.to_level(split, N.tcn_series_predict(model, data, split, data.origins[split]))
    return data.to_level(split, N.predict(model, data.tensors(split, L)[0]))


def best_config(study, arch):
    """Melhores hiperparâmetros no formato aceito por N.train (inclui L)."""
    p = dict(study.best_params)
    if arch == "tcn":
        k = p["kernel"]
        p["blocks"] = p.pop(f"blocks_k{k}")
        p["L"] = N.receptive_field(k, p["blocks"])
    return p


def search(arch, station):
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=f"{arch}_{station}", storage=f"sqlite:///{(OPT_DIR / f'{arch}_{station}.db').as_posix()}",
        direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=5))
    data = N.StationData(station, SEARCH_H)

    def objective(trial):
        hp = space(trial, arch)
        L, lr = hp.pop("L"), hp.pop("lr")
        model, hist, sec = N.train(data, arch, L, lr, seed=0, max_epochs=SEARCH_EPOCHS,
                                   patience=SEARCH_PATIENCE, trial=trial, **hp)
        rmse = metrics(data.y[data.origins["val"] + SEARCH_H], predict_split(model, data, arch, L, "val"))["rmse"]
        trial.set_user_attr("seconds", sec)
        trial.set_user_attr("epochs", len(hist))
        trial.set_user_attr("params", N.n_params(model))
        print(f"[{arch} {station}] trial {trial.number}: RMSE val={rmse:.4f} L={L} {trial.params} "
              f"({len(hist)} épocas, {sec:.0f} s)", flush=True)
        return rmse

    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    if done < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - done)
    study.trials_dataframe().to_csv(TAB_DIR / f"optuna_{arch}_{station}.csv", index=False)
    return best_config(study, arch)


def final(arch, station, best):
    PART_DIR.mkdir(parents=True, exist_ok=True)
    hp = dict(best)
    L, lr = hp.pop("L"), hp.pop("lr")
    for h in HORIZONS_H:
        data = N.StationData(station, h)
        for seed in SEEDS:
            out = PART_DIR / f"{arch}_{station}_h{h}_s{seed}.parquet"
            if out.exists():
                continue
            model, hist, sec = N.train(data, arch, L, lr, seed=seed, **hp)
            frames = []
            for split in ("val", "test"):
                yhat = predict_split(model, data, arch, L, split)
                frames.append(prediction_frame(data.df, station, split, h, data.origins[split], yhat,
                                               seed=seed, epochs=len(hist), seconds=sec, n_params=N.n_params(model)))
            pd.concat(frames).to_parquet(out, index=False)
            print(f"[{arch} {station}] final h={h} seed={seed}: {len(hist)} épocas, {sec:.0f} s", flush=True)


def run_pair(arch, station):
    best = search(arch, station)
    (OPT_DIR / f"{arch}_{station}_best.json").write_text(json.dumps(best, indent=2))
    print(f"[{arch} {station}] melhor configuração: {best}", flush=True)
    final(arch, station, best)


def keep_awake():
    """Pede ao Windows para não suspender o sistema enquanto este processo roda
    (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); o pedido termina junto com o processo."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except (AttributeError, OSError):
        pass


def run_all():
    keep_awake()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [(a, s) for a in ARCHS for s in STATIONS]

    def launch(pair):
        a, s = pair
        with open(LOG_DIR / f"nn_{a}_{s}.log", "a", encoding="utf-8") as log:
            t0 = time.time()
            code = subprocess.call([sys.executable, "-u", __file__, a, s], stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"{a} {s}: código {code}, {(time.time() - t0) / 60:.0f} min", flush=True)
        return code

    with ThreadPoolExecutor(WORKERS) as ex:
        codes = list(ex.map(launch, pairs))
    failed = [f"{a} {s}" for (a, s), code in zip(pairs, codes) if code]
    if failed:
        sys.exit(f"falharam: {', '.join(failed)} (ver {LOG_DIR}); rode run-all de novo para retomar")
    print("todos os pares terminaram", flush=True)


def merge():
    expected = len(STATIONS) * len(HORIZONS_H) * len(SEEDS)
    for arch in ARCHS:
        parts = sorted(PART_DIR.glob(f"{arch}_*.parquet"))
        if parts:
            save_predictions(arch, [pd.read_parquet(p) for p in parts])
            print(arch, len(parts), "treinos" if len(parts) == expected else f"treinos (INCOMPLETO: esperados {expected})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["run-all"]:
        run_all()
    elif a == ["merge"]:
        merge()
    elif len(a) == 2 and a[0] in ARCHS and a[1] in STATIONS:
        run_pair(*a)
    else:
        sys.exit(f"uso: python src/nn_experiment.py run-all | merge | <{'|'.join(ARCHS)}> <{'|'.join(STATIONS)}>")
