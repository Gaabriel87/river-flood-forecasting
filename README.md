# Previsão de nível de rio para alerta de cheias

Código e dados do artigo **"Previsão de nível de rio para alerta de cheias"** (PPGEC/UPE, 2026), que replica e estende
Atashi et al. (2022) no Red River of the North (EUA). São comparados sete modelos (random walk, SARIMA, Random Forest,
MLP, LSTM, GRU e TCN) na previsão do nível horário de três estações do USGS, em horizontes de 6 h a 1 semana.

Todo número, tabela e figura do artigo sai destes scripts, a partir dos dados brutos incluídos no repositório.

![Nível horário nas três estações, com a divisão em treino, validação e teste](docs/figures/fig_series.png)

## Em resumo

- **Problema:** prever o nível do rio 6 h, 12 h, 1 dia, 3 dias e 1 semana à frente.
- **Dados:** 12 anos de nível horário (nov/2007 a dez/2019) em Grand Forks, Drayton e Pembina, de montante para jusante.
- **Comparação justa:** todos os modelos são avaliados exatamente nos mesmos pontos, sempre contra um random walk.
- **Sem vazamento na escolha dos modelos:** divisão cronológica 70/15/15, escolhas feitas na validação e teste avaliado
  uma única vez.
- **Foco em cheias:** além do RMSE, MAE e NSE gerais, há métricas só para as horas acima do percentil 95 do treino e
  teste de Diebold–Mariano entre os modelos.

A onda de cheia leva tempo para descer o rio. No treino, a correlação entre as variações de nível é máxima com 29 h de
defasagem entre Grand Forks e Drayton e com 7 h entre Drayton e Pembina:

![Correlação cruzada entre as estações, por defasagem em horas](docs/figures/fig_ccf.png)

O random walk é a referência que os outros modelos precisam superar. RMSE na **validação**, em pés:

| Estação | 6 h | 12 h | 1 dia | 3 dias | 1 semana |
|---|---|---|---|---|---|
| Grand Forks | 0,087 | 0,170 | 0,331 | 0,886 | 1,631 |
| Drayton | 0,143 | 0,282 | 0,551 | 1,513 | 2,968 |
| Pembina | 0,159 | 0,316 | 0,621 | 1,718 | 3,423 |

## Começo rápido

Requer Python 3.13; roda só em CPU. No Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No Linux ou macOS, ative com `source .venv/bin/activate`.

Estes três comandos levam cerca de 1 minuto e geram a tabela acima, sem treinar nenhum modelo pesado:

```bash
python src/preprocess.py
python src/random_walk.py
python src/final_report.py val
```

`final_report.py` usa os modelos que já tiverem previsões salvas; os demais entram conforme forem treinados.

<details>
<summary>Erro <code>OSError: [Errno 2] No such file or directory</code> ao instalar no Windows</summary>

O PyTorch tem arquivos com caminhos longos, e a instalação falha quando o caminho total passa de 260 caracteres. Clone o
repositório numa pasta de caminho curto ou ative o suporte a caminhos longos do Windows.
</details>

## Estrutura

```
data/raw/            dados brutos do USGS (os mesmos usados no artigo)
src/                 código, um script por etapa
  config.py            estações, período, divisão, horizontes e sementes
  common.py            conjunto de avaliação comum e métricas
tests/               testes automáticos
docs/figures/        figuras deste README
requirements.txt     versões exatas das bibliotecas

Criadas ao rodar (fora do Git):
data/processed/      séries horárias limpas
results/tables/      tabelas (CSV)
results/figures/     figuras (PNG)
results/predictions/ previsões de validação e teste de cada modelo (Parquet)
results/optuna/      estudos do Optuna e melhores configurações das redes
results/logs/        registro do treino das redes
```

## Reprodução, etapa por etapa

Rode os comandos na raiz do repositório, com o ambiente ativado. Os tempos são os medidos em um PC com CPU de 12 núcleos e 17 GB de RAM.

| # | Comando | O que faz | Tempo |
|---|---|---|---|
| 1 | `python src/download_data.py` | Opcional: baixa a altura da régua (código 00065) pela API Water Data do USGS. Mantém os arquivos que já existem, a menos que receba `--sobrescrever` | ~2 min |
| 2 | `python src/preprocess.py` | Média horária, interpolação de lacunas de até 8 h, segmentos e divisão 70/15/15 | <1 min |
| 3 | `python src/analysis.py` | Estatísticas, STL, ADF/KPSS, ACF/PACF e correlação cruzada (só no treino) | ~2 min |
| 4 | `python src/random_walk.py` | Referência de random walk (passeio aleatório) | <1 min |
| 5 | `python src/sarima.py select <estação>` | Busca das ordens do SARIMA pelo AIC (uma estação por vez; rode as três) | ~25–40 min por estação |
| 6 | `python src/sarima.py forecast` | Previsões do SARIMA com o modelo de menor AIC | ~2 min |
| 7 | `python src/random_forest.py` e depois `python src/random_forest.py merge` | Grade do Random Forest na validação e previsões | ~1 h |
| 8 | `python src/nn_experiment.py run-all` e depois `python src/nn_experiment.py merge` | Optuna e treino final das quatro redes (3 treinos em paralelo, 4 threads cada) | ~10 h |
| 9 | `python src/evaluate.py` | Métricas na **validação** | <1 min |
| 10 | `python src/final_report.py val` | Tabelas, Diebold–Mariano e figuras na validação | ~1 min |
| 11 | `python src/final_report.py test` | **Avaliação única no teste**, com os modelos já escolhidos | ~1 min |

Os passos 5 a 8 são independentes entre si e podem rodar em
qualquer ordem depois do passo 2. O passo 8 é retomável: se for interrompido, rode `run-all` de novo; ele aproveita as
tentativas do Optuna já salvas em `results/optuna/` e pula os treinos finais já concluídos.

### Sobre o conjunto de teste

O teste foi avaliado uma única vez, em 17/10/2026, com todos os modelos já escolhidos na validação. `evaluate.py` e
`final_report.py` usam a validação por padrão; o argumento `test` existe só para essa avaliação final. Nenhuma escolha
de modelo deve ser feita olhando o teste.

## Onde está cada tabela e figura do artigo

| Artigo | Arquivo | Script |
|---|---|---|
| Tabela 1 (dados por estação) | `results/tables/data_summary.csv` | `preprocess.py` |
| Tabela 2 (espaço de busca das redes) | definido em `src/nn_experiment.py` (`space`) | — |
| Tabela 3 (ADF e KPSS) | `results/tables/stationarity.csv` | `analysis.py` |
| Figura 1 (séries e divisão) | `results/figures/fig_series.png` | `analysis.py` |
| Figura 2 (STL anual) | `results/figures/fig_stl_daily.png` | `analysis.py` |
| Figura 3 (ACF e PACF) | `results/figures/fig_acf_pacf.png` | `analysis.py` |
| Figura 4 (correlação cruzada) | `results/figures/fig_ccf.png` | `analysis.py` |
| Seção 3.6.2 (busca do SARIMA) | `results/tables/sarima_selection_*.csv`, `sarima_chosen.csv` | `sarima.py` |
| Seção 3.6.3 (grade do Random Forest) | `results/tables/rf_grid.csv` | `random_forest.py` |
| Tabela 4 (configurações e custo das redes) | `results/optuna/*_best.json`, `results/tables/results_nn_cost.csv` | `nn_experiment.py`, `final_report.py` |
| Tabela 5 (RMSE no teste) | `results/tables/results_test_rmse.csv` | `final_report.py test` |
| Figura 5 (ganho sobre o random walk) | `results/figures/fig_skill_test.png` | `final_report.py test` |
| Tabela 6 (melhor rede × SARIMA) | `results/tables/metrics_test.csv`, `results_test_dm.csv` | `final_report.py test` |
| Tabela 7 (RMSE nas cheias) | `results/tables/results_test_peak_rmse.csv` | `final_report.py test` |
| Figura 6 (cheia de 2019 em Pembina) | `results/figures/fig_flood_test.png` | `final_report.py test` |
| Seção 4.5 (RMSE normalizado) | `results/tables/results_test_rmse_norm.csv`, `results_test_rmse_z.csv` | `final_report.py test` |
| NSE (seção 4.2) | `results/tables/results_test_nse.csv` | `final_report.py test` |

## Decisões que afetam a reprodução

- **Configurações compartilhadas** ficam em `src/config.py`: estações, período (01/11/2007 a 31/12/2019, UTC), regra
  das 8 horas, divisão 70/15/15, horizontes e as cinco sementes (0 a 4).
- **Conjunto de avaliação comum** (`src/common.py`): um par (origem, alvo) só entra se a janela de 168 h e o alvo
  estiverem no mesmo trecho contínuo e no mesmo conjunto. Todos os modelos são avaliados nos mesmos pontos.
- **Sementes**: o Random Forest usa a semente 0; nas redes, o Optuna usa a semente 0 no amostrador e nas tentativas, e
  o treino final repete cada configuração com as sementes 0 a 4.
- **Determinismo**: com as mesmas sementes, versões de bibliotecas (`requirements.txt`) e número de threads
  (`NN_THREADS`, padrão 4), os resultados se repetem nesta máquina. Em outro hardware, o treino das redes em CPU pode
  diferir nas últimas casas decimais.
- **Dados**: a API do USGS pode revisar registros antigos. Para reproduzir exatamente o artigo, use os arquivos
  de `data/raw/` que acompanham o repositório em vez de baixar de novo (pule o passo 1).
- **Estação de Pembina**: o código é 05102490. O código 05102500 é de Emerson, no Canadá, e não tem série sub-diária.

## Extensão com dados brasileiros (opcional)

O mesmo código roda no Rio Uruguai (São Borja, Itaqui e Uruguaiana, 2015–2024) com dados de telemetria da ANA,
escolhendo o rio pela variável de ambiente `RIO`:

```bash
export RIO=uruguai          # no PowerShell: $env:RIO = "uruguai"
python src/download_ana.py 75780000 75900000 77150000 --inicio 2014-01 --fim 2024-12
python src/preprocess.py
python src/analysis.py
```

Os demais passos funcionam do mesmo jeito, e as saídas vão para subpastas `uruguai/`. Sem `RIO`, tudo roda no Red River,
como no artigo; para voltar, use `unset RIO` (no PowerShell, `Remove-Item Env:RIO`).

## Testes

```bash
python -m pip install -r requirements-dev.txt
pytest
```

Os testes usam uma série sintética e conferem, entre outros pontos, que nenhuma janela cruza lacunas ou conjuntos, que a
previsão vetorizada do SARIMA é igual à do statsmodels e que o treino das redes se repete com a mesma semente. O GitHub
Actions roda os testes e o começo rápido a cada push.

## Fonte dos dados

U.S. Geological Survey, [Water Data for the Nation](https://waterdata.usgs.gov/): estações 05082500 (Grand Forks),
05092000 (Drayton) e 05102490 (Pembina), parâmetro 00065 (altura da régua, em pés).

## Referência

ATASHI, V. et al. Water level forecasting using deep learning time-series analysis: a case study of Red River of the
North. *Water*, v. 14, n. 12, 1971, 2022. DOI: 10.3390/w14121971.
