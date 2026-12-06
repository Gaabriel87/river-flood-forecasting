# Previsão de nível de rio para alerta de cheias

**Gabriel Monteiro de Andrade Fonseca** · Programa de Pós-Graduação em Engenharia da Computação (PPGEC), Universidade de
Pernambuco (UPE), Campus Caruaru

Código e dados do artigo **"Previsão de nível de rio para alerta de cheias"** (PPGEC/UPE, 2026), que replica e estende
Atashi et al. (2022) no Red River of the North (EUA). São comparados sete modelos (random walk, SARIMA, Random Forest,
MLP, LSTM, GRU e TCN) na previsão do nível horário de três estações do USGS, em horizontes de 6 h a 1 semana.

Todo número, tabela e figura do artigo sai destes scripts, a partir dos dados brutos incluídos no repositório. Os
resultados já calculados estão em [`results/`](results), então não é preciso treinar os modelos para consultá-los.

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

## Resultados

Resultados no conjunto de teste (março de 2018 a dezembro de 2019), avaliado uma única vez:

- **As redes neurais tiveram o menor erro médio** nas 15 combinações de estação e horizonte. O RMSE do random walk caiu em
  até 80% em 6 h e 35% em 1 semana.
- **A vantagem sobre o SARIMA é pequena:** de 1% a 14%, e significativa em 7 dos 15 casos.
- **Nas cheias, o SARIMA foi melhor em 1 semana**, nas três estações. Um erro médio menor não garante previsões melhores
  nos picos, que são o que importa para o alerta.
- **Com 1 semana de antecedência, nenhum modelo antecipa o início da subida.** Todos usam só o nível da própria estação; o
  próximo passo é incluir as estações de montante.

![Redução do RMSE em relação ao random walk no teste, por estação e horizonte](docs/figures/fig_skill_test.png)

### Melhor rede × SARIMA

Em negrito, as diferenças significativas a 5%.

| Estação | Horizonte | Melhor rede | RMSE da rede (ft) | RMSE do SARIMA (ft) | Redução | p (Diebold–Mariano) |
|---|---|---|---|---|---|---|
| Grand Forks | 6 h | LSTM | 0,053 | 0,057 | 6,2% | **0,007** |
| Grand Forks | 12 h | LSTM | 0,111 | 0,125 | 11,7% | **< 0,001** |
| Grand Forks | 1 dia | LSTM | 0,263 | 0,289 | 8,8% | **< 0,001** |
| Grand Forks | 3 dias | TCN | 1,219 | 1,331 | 8,4% | 0,232 |
| Grand Forks | 1 semana | GRU | 3,001 | 3,479 | 13,7% | 0,124 |
| Drayton | 6 h | GRU | 0,034 | 0,035 | 0,9% | 0,261 |
| Drayton | 12 h | TCN | 0,074 | 0,074 | 1,1% | 0,110 |
| Drayton | 1 dia | MLP | 0,175 | 0,180 | 2,5% | 0,144 |
| Drayton | 3 dias | GRU | 0,847 | 0,939 | 9,8% | **0,044** |
| Drayton | 1 semana | TCN | 2,899 | 3,022 | 4,1% | 0,433 |
| Pembina | 6 h | TCN | 0,040 | 0,041 | 2,3% | **0,031** |
| Pembina | 12 h | TCN | 0,088 | 0,088 | 0,9% | 0,362 |
| Pembina | 1 dia | LSTM | 0,193 | 0,206 | 6,3% | **0,028** |
| Pembina | 3 dias | LSTM | 0,870 | 0,963 | 9,7% | **0,011** |
| Pembina | 1 semana | TCN | 2,803 | 3,064 | 8,5% | 0,070 |

### Nas horas de cheia, 1 semana à frente

RMSE (ft) nas horas com nível acima do percentil 95 do treino. Em negrito, o menor de cada estação.

| Modelo | Grand Forks | Drayton | Pembina |
|---|---|---|---|
| Random walk | 9,291 | 5,426 | 5,361 |
| SARIMA | **6,475** | **1,761** | **2,093** |
| Random Forest | 8,628 | 5,293 | 4,134 |
| MLP | 7,381 | 3,357 | 3,226 |
| LSTM | 7,209 | 3,734 | 3,046 |
| GRU | 7,097 | 3,372 | 2,738 |
| TCN | 7,537 | 3,632 | 2,892 |

![Nível observado e previsto em Pembina na cheia de 2019, 1 dia e 1 semana à frente](docs/figures/fig_flood_test.png)

<details>
<summary><b>RMSE de todos os modelos no teste</b></summary>

Em pés. Nas redes, média ± desvio padrão entre 5 sementes. Em negrito, o menor de cada estação e horizonte.

| Estação | Modelo | 6 h | 12 h | 1 dia | 3 dias | 1 semana |
|---|---|---|---|---|---|---|
| Grand Forks | Random walk | 0,192 | 0,380 | 0,749 | 2,092 | 3,933 |
| Grand Forks | SARIMA | 0,057 | 0,125 | 0,289 | 1,331 | 3,479 |
| Grand Forks | Random Forest | 0,068 | 0,141 | 0,328 | 1,371 | 3,301 |
| Grand Forks | MLP | 0,059 ± 0,001 | 0,124 ± 0,001 | 0,288 ± 0,008 | 1,255 ± 0,020 | 3,081 ± 0,088 |
| Grand Forks | LSTM | **0,053 ± 0,001** | **0,111 ± 0,002** | **0,263 ± 0,007** | 1,247 ± 0,035 | 3,004 ± 0,033 |
| Grand Forks | GRU | 0,054 ± 0,001 | 0,115 ± 0,003 | 0,265 ± 0,013 | 1,268 ± 0,024 | **3,001 ± 0,068** |
| Grand Forks | TCN | 0,055 ± 0,001 | 0,115 ± 0,002 | 0,264 ± 0,007 | **1,219 ± 0,021** | 3,061 ± 0,078 |
| Drayton | Random walk | 0,170 | 0,339 | 0,674 | 1,960 | 4,168 |
| Drayton | SARIMA | 0,035 | 0,074 | 0,180 | 0,939 | 3,022 |
| Drayton | Random Forest | 0,055 | 0,113 | 0,249 | 1,042 | 3,416 |
| Drayton | MLP | 0,038 ± 0,002 | 0,075 ± 0,001 | **0,175 ± 0,005** | 0,881 ± 0,008 | 2,920 ± 0,070 |
| Drayton | LSTM | 0,038 ± 0,001 | 0,079 ± 0,001 | 0,181 ± 0,003 | 0,922 ± 0,034 | 2,975 ± 0,082 |
| Drayton | GRU | **0,034 ± 0,000** | 0,076 ± 0,002 | 0,179 ± 0,011 | **0,847 ± 0,022** | 2,921 ± 0,127 |
| Drayton | TCN | 0,036 ± 0,001 | **0,074 ± 0,000** | 0,179 ± 0,008 | 0,943 ± 0,016 | **2,899 ± 0,078** |
| Pembina | Random walk | 0,177 | 0,352 | 0,697 | 2,023 | 4,327 |
| Pembina | SARIMA | 0,041 | 0,088 | 0,206 | 0,963 | 3,064 |
| Pembina | Random Forest | 0,052 | 0,118 | 0,254 | 1,081 | 3,284 |
| Pembina | MLP | 0,041 ± 0,001 | 0,091 ± 0,002 | 0,208 ± 0,006 | 0,916 ± 0,026 | 2,950 ± 0,070 |
| Pembina | LSTM | 0,041 ± 0,001 | 0,090 ± 0,002 | **0,193 ± 0,003** | **0,870 ± 0,055** | 2,870 ± 0,072 |
| Pembina | GRU | 0,042 ± 0,001 | 0,091 ± 0,004 | 0,199 ± 0,006 | 0,938 ± 0,051 | 2,810 ± 0,037 |
| Pembina | TCN | **0,040 ± 0,001** | **0,088 ± 0,001** | 0,197 ± 0,002 | 0,875 ± 0,029 | **2,803 ± 0,043** |

</details>

## Começo rápido

Requer Python 3.13; roda só em CPU. No Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No Linux ou macOS, ative com `source .venv/bin/activate`.

Estes três comandos levam poucos minutos. Eles refazem os dados processados e o random walk, a referência que os outros
modelos precisam superar, e montam o relatório da validação com as previsões já salvas dos demais modelos:

```bash
python src/preprocess.py
python src/random_walk.py
python src/final_report.py val
```

O RMSE do random walk na **validação**, em pés, deve ser este:

| Estação | 6 h | 12 h | 1 dia | 3 dias | 1 semana |
|---|---|---|---|---|---|
| Grand Forks | 0,087 | 0,170 | 0,331 | 0,886 | 1,631 |
| Drayton | 0,143 | 0,282 | 0,551 | 1,513 | 2,968 |
| Pembina | 0,159 | 0,316 | 0,621 | 1,718 | 3,423 |

`final_report.py` usa todos os modelos com previsões em `results/predictions/`.

<details>
<summary>Erro <code>OSError: [Errno 2] No such file or directory</code> ao instalar no Windows</summary>

O PyTorch tem arquivos com caminhos longos, e a instalação falha quando o caminho total passa de 260 caracteres. Clone o
repositório numa pasta de caminho curto ou ative o suporte a caminhos longos do Windows.
</details>

## Estrutura

```
data/raw/            dados brutos do USGS (os mesmos usados no artigo)
data/processed/      séries horárias limpas, geradas por src/preprocess.py
src/                 código, um script por etapa
  config.py            estações, período, divisão, horizontes e sementes
  common.py            conjunto de avaliação comum e métricas
tests/               testes automáticos
docs/figures/        figuras deste README
requirements.txt     versões exatas das bibliotecas

Resultados do artigo, gerados pelos scripts:
results/tables/      tabelas (CSV)
results/figures/     figuras (PNG)
results/predictions/ previsões de validação e teste de cada modelo (Parquet)
results/optuna/      estudos do Optuna e melhores configurações das redes
results/logs/        registro do treino das redes
```

### Dados processados

Cada arquivo `data/processed/<estação>_hourly.csv` tem uma linha por hora, de 01/11/2007 a 31/12/2019 (106.656 linhas):

| Coluna | Conteúdo |
|---|---|
| `time` | Hora, em UTC |
| `level` | Nível médio da hora, em pés; vazio nas lacunas de mais de 8 h |
| `interpolated` | `True` se o valor foi interpolado (lacuna de até 8 h) |
| `segment` | Número do trecho contínuo; vazio nas lacunas de mais de 8 h |
| `split` | Conjunto: `train`, `val` ou `test` |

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

Como `results/` acompanha o repositório, os passos 9 a 11 rodam sem treinar nada. Para repetir também a busca de
hiperparâmetros das redes, apague `results/optuna/` antes do passo 8; sem isso, ele reaproveita a busca do artigo e refaz
só os treinos finais. Os scripts sobrescrevem os arquivos de `results/`; para voltar aos do artigo, use
`git restore results`.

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

## Como citar

FONSECA, Gabriel Monteiro de Andrade. **Previsão de nível de rio para alerta de cheias**. Caruaru: Universidade de
Pernambuco, Programa de Pós-Graduação em Engenharia da Computação, 2026.

## Referência

ATASHI, V. et al. Water level forecasting using deep learning time-series analysis: a case study of Red River of the
North. *Water*, v. 14, n. 12, 1971, 2022. DOI: 10.3390/w14121971.

## Licença

Código sob a [licença MIT](LICENSE). Os dados brutos são do USGS e de domínio público.
