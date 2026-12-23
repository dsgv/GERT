# GERT: Graph-Enhanced Multi-Table Retrieval over Complex Multi-Database Schemas

Official code, benchmark data, and experiment artifacts for **GERT (Graph-Enhanced Retrieval of Tables)**, a training-free, zero-online-LLM table-level schema-linking framework for multi-table text-to-SQL over open multi-database repositories.

## Method Overview

Given an open multi-database candidate space without target database identifiers, GERT retrieves a connected top-$K$ ($K=15$) candidate table set in four online stages over the disjoint union of table-level foreign-key graphs:

1. **Semantic Seed Initialization**: Encodes the question, tables, and columns with a single dense encoder (BGE-M3, 1,024 dimensions) and locates the top-$k_s$ ($k_s=20$) initial semantic seeds globally.
2. **Database-Aware Foreign-Key Graph Propagation**: Computes a column-level max-similarity database-context prior across candidate databases, standardizes it into $z_{\text{db}}$, and combines it with exponential seed-rank decay ($\mu=0.20$, $\lambda=0.8$) inside sparse personalized PageRank ($\alpha=0.85$, tolerance $10^{-6}$, max 100 iterations) to suppress cross-database distractors while recovering weakly signaled bridge tables.
3. **Semantic-Structural Score Fusion**: Fuses $L_1$-normalized reciprocal-rank semantic scores with the stationary PPR distribution ($s_{\text{final}} = (1-\beta)\bar{s}_{\text{ret}} + \beta\bar{s}_{\text{ppr}}$, default $\beta=0.85$).
4. **Connectivity-Guaranteed Top-$K$ Selection**: Scans candidates in descending fused-score order and atomically inserts highest-scoring minimum-hop bridge paths whenever a candidate is foreign-key-reachable from already selected tables in the same database, strictly guaranteeing 100% intra-database foreign-key reachability.

## Environment

- Python 3.10+ (verified on Python 3.12)
- A running Neo4j server with vector index support (for full graph-indexed main benchmark runs)
- An OpenAI-compatible embedding API (`.env.template` defaults to `BAAI/bge-m3`, 1,024 dimensions)

Run all commands from the repository root. Create a virtual environment, activate it, and install dependencies:

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.template -Destination .env }
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
if [ ! -e .env ]; then cp .env.template .env; fi
```

Edit `.env` and configure `NEO4J_BOLT_URL`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `Embed_API_KEY`, and `Embed_API_BASE` with your own credentials.

> **Caution**: Use a dedicated Neo4j database for reproduction. Graph construction clears existing nodes, relationships, and vector indexes in the configured database before building the selected benchmark's schema graph.

## Benchmarks (`data/`)

All three multi-database benchmarks evaluate multi-table queries ($\ge 2$ gold tables) over full global multi-database pools:

| Dataset argument | Benchmark | Databases | Tables | Multi-Table Queries |
| --- | --- | ---: | ---: | ---: |
| `spider` | SpiderUnion | 166 | 876 | 263 |
| `bird` | BirdUnion | 80 | 597 | 1,170 |
| `synlink` | SynLink | 300 | 2,965 | 967 |

> **SQLite Databases (for Downstream Execution Evaluation Only)**: Schema metadata and retrieval benchmarks are included directly under `data/`. To rerun end-to-end SQL execution in `experiments/03_downstream_text2sql/`, download the official SQLite `dev_database` files from the **BIRD** benchmark release (for BirdUnion) and the **OmniSQL** release (for SynLink), and configure `BIRD_DB_ROOT` and `SYNLINK_DB_ROOT` in `experiments/03_downstream_text2sql/.env`.

## Run and Evaluate GERT

### 1. Main Benchmark Execution

```bash
python experiments/01_main_benchmark/run_main_experiments.py --dataset bird --gert-only
python experiments/01_main_benchmark/run_main_experiments.py --dataset spider --gert-only
python experiments/01_main_benchmark/run_main_experiments.py --dataset synlink --gert-only
```

Use `--force` to overwrite an existing prediction file and rebuild the graph. Omitting `--gert-only` also runs the fixed-hop baselines (`GERT_1hop`, `GERT_2hop`).

### 2. Retrieval Evaluation ($K=15$)

```bash
python experiments/01_main_benchmark/scripts/calculate_overall_metrics_from_path.py experiments/01_main_benchmark/results/GERT/GERT_SpiderUnion.json --k 15 --method GERT
python experiments/01_main_benchmark/scripts/calculate_overall_metrics_from_path.py experiments/01_main_benchmark/results/GERT/GERT_BirdUnion.json --k 15 --method GERT
python experiments/01_main_benchmark/scripts/calculate_overall_metrics_from_path.py experiments/01_main_benchmark/results/GERT/GERT_SynLink.json --k 15 --method GERT
```

## Repository Structure & Experiment Modules

- [**Main Benchmark (`experiments/01_main_benchmark/`)**](experiments/01_main_benchmark/README.md): Main comparative evaluation, gold-table-count stratification, latency benchmarks, and standardized retrieval outputs under `results/`.
- [**Ablation Study (`experiments/02_ablation_study/`)**](experiments/02_ablation_study/README.md): Component ablations (`w/o DB-Context Prior`, `w/o Graph Propagation`, `w/o Seed Decay`) and hyperparameter sensitivity ($k_s, \alpha, \mu, \beta, \lambda$).
- [**Downstream Text-to-SQL (`experiments/03_downstream_text2sql/`)**](experiments/03_downstream_text2sql/README.md): End-to-end SQL generation and execution evaluation across Zero-Shot, MAC-SQL, and DIN-SQL pipelines.
- [**Mechanistic Analysis (`experiments/04_mechanistic_analysis/`)**](experiments/04_mechanistic_analysis/README.md): Missed gold-table recovery, foreign-key distance stratification, and output schema connectivity (`OutConn`) vs. Shortest-Path and Steiner-Tree.
- [**GERT Components (`experiments/05_gert_components/`)**](experiments/05_gert_components/README.md): Standalone modules for column-level database disambiguation, connectivity-guaranteed top-$K$ selection, and full-suite evaluation.
- [**Cascade Baseline (`experiments/06_cascade_baseline/`)**](experiments/06_cascade_baseline/README.md): Controlled hard single-database routing cascades (`Top1-Seed DB + PPR`, `ColMax-DB + PPR`, `LinkAlign-DB + PPR`) vs. GERT's global soft pool.

## License

Original GERT code is licensed under the [Apache License, Version 2.0](LICENSE).

Third-party code retains its original licenses and copyright notices. Benchmark datasets and externally accessed model weights remain subject to their respective providers' terms.
