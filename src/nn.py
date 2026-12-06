"""Redes neurais (MLP, LSTM, GRU, TCN) com configuração de treino comum (seções 3.6.4–3.8).

Todas as redes recebem a mesma entrada e preveem o mesmo alvo:
  * entrada: janela de L horas com dois canais: o nível normalizado por min-max (mínimo e
    máximo do treino) e a 1ª diferença horária dividida pelo seu desvio padrão no treino.
    Só o nível, numa escala de 9 a 53 ft, deixa as variações horárias (~0,01 ft) quase
    invisíveis para a rede; a 1ª diferença é a série estacionária indicada pela análise;
  * alvo: variação y(t + h) − y(t), dividida pelo desvio padrão dessa variação no treino
    (o mesmo alvo do Random Forest); a previsão volta à escala original em pés.
Treino comum: perda MSE, Adam, mini-batches, até MAX_EPOCHS épocas com early stopping
pela perda na validação (paciência PATIENCE), mantendo os pesos da melhor época.
"""
import copy
import math
import os
import time

import numpy as np
import torch
from torch import nn

from common import load_station, sample_origins

MAX_EPOCHS = 200
PATIENCE = 20
BATCH = 512
TRAIN_STRIDE = 12         # uma origem de treino a cada 12 h (janelas vizinhas são quase iguais)
ES_VAL_STRIDE = 4         # early stopping com 1 a cada 4 origens da validação
torch.set_num_threads(int(os.environ.get("NN_THREADS", "4")))  # 3 treinos em paralelo × 4 threads


# ---------------------------------------------------------------- dados
class StationData:
    """Série normalizada e índices de origens válidas de uma estação para um horizonte."""

    def __init__(self, name, h):
        self.name, self.h = name, h
        self.df = load_station(name)
        y = self.df["level"].to_numpy()
        tr = self.df["split"].to_numpy() == "train"
        self.lo, self.hi = np.nanmin(y[tr]), np.nanmax(y[tr])
        self.y = y
        self.z = (y - self.lo) / (self.hi - self.lo)            # min-max do treino
        dy = np.diff(y, prepend=np.nan)
        dy_sd = np.nanstd(dy[tr])
        dz = np.nan_to_num(dy / dy_sd)                           # 1ª diferença padronizada
        self.feat = np.stack([self.z, dz], axis=1).astype(np.float32)   # T × 2 canais
        self.origins = {s: sample_origins(self.df, h, s) for s in ("train", "val", "test")}
        self.origins["train"] = self.origins["train"][::TRAIN_STRIDE]
        self.origins["val_es"] = self.origins["val"][::ES_VAL_STRIDE]
        self.split_arr = self.df["split"].to_numpy()
        self.seg_arr = self.df["segment"].to_numpy()
        o = self.origins["train"]
        self.d_sd = float(np.std(y[o + h] - y[o]))               # escala do alvo

    def tensors(self, split, L):
        o = self.origins[split]
        idx = o[:, None] + np.arange(-L + 1, 1)[None, :]
        X = torch.tensor(self.feat[idx])                         # n × L × 2
        t = torch.tensor((self.y[o + self.h] - self.y[o]) / self.d_sd, dtype=torch.float32)
        return X, t

    def to_level(self, split, pred_scaled):
        o = self.origins[split]
        return self.y[o] + np.asarray(pred_scaled) * self.d_sd


# ---------------------------------------------------------------- arquiteturas
class MLP(nn.Module):
    def __init__(self, L, units=64, layers=2, dropout=0.1, **_):
        super().__init__()
        mods, d = [nn.Flatten()], 2 * L
        for _ in range(layers):
            mods += [nn.Linear(d, units), nn.ReLU(), nn.Dropout(dropout)]
            d = units
        mods.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Recurrent(nn.Module):
    def __init__(self, cell, units=64, layers=1, dropout=0.1, **_):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(2, units, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, d, dropout):
        super().__init__()
        self.pad = (k - 1) * d                                       # preenchimento só à esquerda (causal)
        self.c1 = nn.Conv1d(c_in, c_out, k, dilation=d)
        self.c2 = nn.Conv1d(c_out, c_out, k, dilation=d)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
        return torch.relu(h + self.skip(x))


class TCN(nn.Module):
    def __init__(self, units=32, blocks=4, kernel=3, dropout=0.1, **_):
        super().__init__()
        self.R = receptive_field(kernel, blocks)
        chans = [2] + [units] * blocks
        self.blocks = nn.Sequential(*[TCNBlock(chans[i], chans[i + 1], kernel, 2 ** i, dropout) for i in range(blocks)])
        self.out = nn.Linear(units, 1)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))                          # n × c × L
        return self.out(h[:, :, -1]).squeeze(-1)

    def series(self, x):
        """x: 1 × 2 × T → saída em cada uma das T posições (1 × T)."""
        h = self.blocks(x)
        return self.out(h.transpose(1, 2)).squeeze(-1)


def receptive_field(kernel, blocks):
    """R = 1 + 2(k − 1)·Σ dᵢ, com duas convoluções por bloco e dᵢ = 1, 2, 4, …"""
    return 1 + 2 * (kernel - 1) * (2 ** blocks - 1)


def runs(data, split):
    """Trechos contínuos (mesmo segmento, mesmo conjunto) como pares (início, fim)."""
    ok = (data.split_arr == split) & ~np.isnan(data.seg_arr)
    seg = np.where(ok, data.seg_arr, -1)
    out, i, n = [], 0, len(seg)
    while i < n:
        if seg[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and seg[j + 1] == seg[i]:
            j += 1
        out.append((i, j + 1))
        i = j + 1
    return out


def tcn_series_predict(model, data, split, origins, chunk=8192):
    """Saída da TCN em cada origem, passando a rede uma vez por trecho contínuo.

    Com R ≤ janela, a saída na última posição de uma janela depende só das R últimas
    entradas, então é igual à saída da série contínua na mesma posição.
    """
    R = model.R
    out = np.full(len(data.z), np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for a, b in runs(data, split):
            for c in range(a, b, chunk):
                lo = max(a, c - R + 1)
                x = torch.tensor(data.feat[lo:min(b, c + chunk)].T)[None]
                y = model.series(x)[0].numpy()
                out[c:min(b, c + chunk)] = y[c - lo:]
    return out[origins]


def build(arch, L, **hp):
    if arch == "mlp":
        return MLP(L, **hp)
    if arch in ("lstm", "gru"):
        return Recurrent(arch, **hp)
    if arch == "tcn":
        return TCN(**hp)
    raise ValueError(arch)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- treino
@torch.no_grad()
def predict(model, X, batch=4096):
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).numpy()


def train(data, arch, L, lr, seed, max_epochs=None, patience=None, trial=None, **hp):
    """Treina uma rede; devolve (modelo com os melhores pesos, histórico, segundos)."""
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    patience = PATIENCE if patience is None else patience
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(arch, L, **hp)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    tva = (data.y[data.origins["val_es"] + data.h] - data.y[data.origins["val_es"]]) / data.d_sd
    if arch == "tcn":
        steps = tcn_train_steps(data, model.R)
        val_pred = lambda: tcn_series_predict(model, data, "val", data.origins["val_es"])
    else:
        Xtr, ttr = data.tensors("train", L)
        Xva = data.tensors("val", L)[0][::ES_VAL_STRIDE]
        val_pred = lambda: predict(model, Xva)
    best, best_state, wait, hist = math.inf, None, 0, []
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        if arch == "tcn":
            for i in torch.randperm(len(steps), generator=gen).tolist():
                x, pos, tgt = steps[i]
                opt.zero_grad()
                loss_fn(model.series(x)[0, pos], tgt).backward()
                opt.step()
        else:
            perm = torch.randperm(len(Xtr), generator=gen)
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad()
                loss_fn(model(Xtr[b]), ttr[b]).backward()
                opt.step()
        val = float(np.mean((val_pred() - tva) ** 2))
        hist.append(val)
        if val < best - 1e-7:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if trial is not None:                                       # poda do Optuna
            trial.report(val, epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, hist, time.time() - t0


def tcn_train_steps(data, R, targets_per_step=1024):
    """Pedaços da série de treino: cada um tem R − 1 horas de contexto e até
    `targets_per_step` posições, das quais entram na perda só as origens de treino."""
    is_origin = np.zeros(len(data.z), bool)
    is_origin[data.origins["train"]] = True
    target = np.zeros(len(data.z), np.float32)
    o = data.origins["train"]
    target[o] = (data.y[o + data.h] - data.y[o]) / data.d_sd
    steps = []
    for a, b in runs(data, "train"):
        for c in range(a, b, targets_per_step):
            e = min(b, c + targets_per_step)
            lo = max(a, c - R + 1)
            pos = np.nonzero(is_origin[c:e])[0] + (c - lo)
            if len(pos) == 0:
                continue
            x = torch.tensor(data.feat[lo:e].T)[None]
            steps.append((x, torch.tensor(pos), torch.tensor(target[lo:e][pos])))
    return steps
