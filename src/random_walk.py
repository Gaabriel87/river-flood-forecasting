"""Referência de passeio aleatório (random walk).

Modelo: y(t) = y(t − 1) + ε(t), com ε ruído branco de média zero. A previsão de menor
erro quadrático h passos à frente é o último valor observado:

    ŷ(t + h | t) = y(t)

Um random walk com drift, y(t) = c + y(t − 1) + ε(t), daria ŷ(t + h | t) = y(t) + h·c.
O drift estimado no treino (média da 1ª diferença) é desprezível nas três estações do
Red River (no máximo 0,018 ft em 168 h, contra RMSE da ordem de pés), por isso fica de fora.

Sem parâmetros; gera previsões para validação e teste no conjunto de avaliação comum.
Saída: results/predictions/random_walk.parquet

Uso:  python src/random_walk.py
"""
from common import HORIZONS_H, STATIONS, load_station, prediction_frame, sample_origins, save_predictions


def main():
    rows = []
    for name in STATIONS:
        df = load_station(name)
        y = df["level"].to_numpy()
        drift = df.loc[df["split"] == "train", "level"].diff().mean()
        print(f"{name}: drift do treino {drift:.2e} por hora ({168 * drift:.3f} em 168 h; não usado)")
        for split in ("val", "test"):
            for h in HORIZONS_H:
                t = sample_origins(df, h, split)
                rows.append(prediction_frame(df, name, split, h, t, y[t]))
    out = save_predictions("random_walk", rows)
    print(out.groupby(["station", "split", "horizon"]).size().unstack("horizon"))


if __name__ == "__main__":
    main()
