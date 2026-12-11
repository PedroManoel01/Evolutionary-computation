# Algoritmos Evolucionários Dinâmicos para Ponderação de Ensembles Online sob Concept Drift

Projeto de avaliação experimental de **Algoritmos Genéticos (AG)** e **Evolução Diferencial (DE)** no simplex $\Delta^8$ para ponderação dinâmica de ensembles online sob *concept drift*, comparando seis estratégias pós-drift (`S1`–`S6`), métodos do estado da arte (**DETO** e **DASE**), baselines online (`B1`–`B7`) e ensembles de referência (`ARF`, `SRP`, `LeveragingBagging`) em seis streams de dados (`SEA-Rec`, `STAGGER-Rec`, `AGR-Abr`, `AGR-Grad`, `RBF-Inc` e `Elec2`) ao longo de 30 sementes independentes.

## Estrutura do Repositório

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/                  # Bases reais baixadas (Elec2) — ignorado no Git
│   ├── synthetic/            # Metadados auxiliares de streams sintéticas — ignorado no Git
│   └── cache/                # Matrizes P (n × M × C) e rótulos y em .npz — ignorado no Git
│
├── src/
│   ├── datasets/             # Loaders da base real (Elec2) e 5 streams sintéticas (river)
│   ├── models/               # Pool de 8 classificadores incrementais e benchmarks (ARF, SRP, LB)
│   ├── evolution/            # Núcleo compartilhado (base.py), AG (ga.py) e DE (de.py) no simplex Δ^M
│   ├── strategies/           # Estratégias pós-drift S1..S6 e arquivo de memória
│   ├── baselines/            # Implementações e adaptadores de DASE e DETO
│   └── evaluation/           # Cache .npz, objetivos, replay prequencial (detectores + B1..B7), métricas e estatística
│
├── scripts/
│   ├── build_cache.py        # Pré-computa matrizes P (pool) e predições dos benchmarks em cache
│   ├── run_de_deto_dase.py   # Grade experimental principal (DE, AG, DETO, DASE, baselines, detector, sensibilidade)
│   ├── run_de_ablation.py    # Estudo de ablação estrutural e paramétrica da Evolução Diferencial
│   └── run_ga_ablation.py    # Estudo de ablação estrutural e paramétrica do Algoritmo Genético
│
├── notebooks/
│   ├── ablacao_de.ipynb            # Análise da ablação do DE
│   ├── ablacao_ga.ipynb            # Análise da ablação do AG
│   ├── analise_de_deto_dase.ipynb  # Comparação principal, testes de Friedman/Nemenyi, Wilcoxon+Holm e curvas
│   └── analise_bases_reais.ipynb   # Análise dedicada à base real (Elec2) e heatmaps de Â12
│
├── tests/
│   └── test_core.py          # Testes unitários (simplex, macro-F1, AG, DE, estratégias, replay, DETO/DASE)
│
├── results/                  # Saídas locais dos experimentos (runs.csv, events.csv, curves.npz) — ignorado no Git
└── docs/
    ├── registro_evolucao_diferencial.md  # Registro técnico e resultados consolidados das 5 fases
    ├── experimentos_resultados.tex       # Seções de planejamento experimental, resultados e tabelas em LaTeX (IEEEtran)
    └── figures/                          # Figuras e tabelas finais dos experimentos
```

## Ambiente

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

No macOS com o Python do python.org, o download do `Elec2` pode falhar por certificado SSL;
use `export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")`.

## Como Reproduzir

O pool de 8 modelos base roda **uma única vez** por `(base, semente)` gerando o cache `.npz`. Todos os experimentos executam por *replay* vetorizado em NumPy sobre esse mesmo cache.

```bash
# 1) Cache das matrizes P (n × M × C), rótulos e predições dos benchmarks (ARF, SRP, LB)
#    EVOCE_CACHE permite guardar o cache fora do repositório (padrão: data/cache)
python scripts/build_cache.py --seeds 30 --workers 8

# 2) Estudos de ablação (n_min = 500)
python scripts/run_de_ablation.py --seeds 30 --workers 12 --n-min 500
python scripts/run_ga_ablation.py --seeds 30 --workers 12 --n-min 500

# 3) Grade experimental principal (DE, AG, DASE, baselines, detector e sensibilidade)
python scripts/run_de_deto_dase.py --seeds 30 --workers 12 --n-min 500 --out results/otimizado_nmin500

# 4) DETO oficial nas 5 bases sintéticas
python scripts/run_de_deto_dase.py --datasets SEA-Rec STAGGER-Rec AGR-Abr AGR-Grad RBF-Inc \
    --seeds 30 --workers 12 --n-min 500 --blocks deto --out results/deto_nmin500

# 5) Testes unitários
pytest -q
```

As tabelas, gráficos e testes estatísticos (Friedman + Nemenyi, Wilcoxon + Holm e $\hat{A}_{12}$) são reproduzidos executando os notebooks em `notebooks/`.

## Principais Módulos

| Módulo | Conteúdo |
|---|---|
| `src/evaluation/cache.py` | Geração e leitura do cache `.npz` por base × semente |
| `src/evolution/base.py` | Tipos e utilitários compartilhados (`OptResult`, amostragem no simplex, diversidade) |
| `src/evolution/ga.py` | AG real no simplex (torneio, BLX-$\alpha$, mutação gaussiana, elitismo/$(\mu+\lambda)$) e busca aleatória (`B7`) |
| `src/evolution/de.py` | Evolução Diferencial no simplex (8 variantes `{rand/1, best/1, current-to-best/1, rand/2} × {bin, exp}`, *dither* e hipermutação) |
| `src/strategies/post_drift.py` | Estratégias pós-drift `S1`–`S6` e arquivo de memória |
| `src/baselines/dase_adapter.py` | Adaptador do método DASE (HCDD + RBFN + DE) sobre o cache prequencial |
| `src/baselines/deto_adapter.py` | Adaptador do DETO oficial (Processos Gaussianos / BO com transferência) sobre o cache prequencial |
| `src/evaluation/replay.py` | Motor de replay: detectores (par de ADWINs, DDM, Oráculo), buffer de warning, gatilhos AG/DE/DETO/DASE e baselines `B1`–`B6` |
| `src/evaluation/metrics.py` | Macro-F1, acurácia, kappa, macro-F1 em janela deslizante, queda/recuperação pós-drift e métricas de detector |
| `src/evaluation/stats.py` | Friedman + Nemenyi (diagrama CD), Wilcoxon pareado + Holm e tamanho de efeito $\hat{A}_{12}$ |

## Documentação dos Resultados

* Registro técnico completo das 5 fases: `docs/registro_evolucao_diferencial.md`
* Seções e tabelas em LaTeX (IEEEtran): `docs/experimentos_resultados.tex`
* Figuras consolidadas: `docs/figures/`
