# 03 Downstream End-to-End Text-to-SQL

This directory evaluates whether table-level retrieval gains translate directly into end-to-end SQL execution accuracy (Table 5) on complex multi-table queries ($\ge 3$ gold tables) in **BirdUnion** and **SynLink**.

## Supported Pipelines

1. **Zero-Shot Text-to-SQL** (`text2sql_experiment.py`): Evaluates `Full Schema` (BirdUnion) and 9 linkers (`CRED-SQL`, `CRUSH4SQL`, `MURRE`, `PPR-SQL`, `HippoRAG 2`, `REaR`, `LinkAlign`, `CORE-T`, `GERT`) over 3 independent runs using DeepSeek-V3.2 (temperature 0, non-thinking mode).
2. **MAC-SQL** (`macsql_birdunion_experiment.py`): Compares the native full-schema selector against plug-and-play GERT on BirdUnion.
3. **DIN-SQL** (`dinsql_birdunion_experiment.py`): Compares the native full-schema selector against plug-and-play GERT on BirdUnion.

## Structure

- `configs/` — YAML configurations (`zeroshot_birdunion.yaml`, `zeroshot_synlink.yaml`, `macsql_birdunion.yaml`, `dinsql_birdunion.yaml`).
- `prompts/` — Zero-shot SQL prompt template (`zero_shot_sql.txt`).
- `scripts/prepare_downstream_prompts.py` — Unified script to build downstream prompts from `../../experiments/01_main_benchmark/results/`.
- `scripts/text2sql_experiment.py` — Zero-shot SQL generation and Top-15-restricted execution evaluation.
- `scripts/macsql_birdunion_experiment.py` / `scripts/dinsql_birdunion_experiment.py` — Multi-stage pipeline runners.
- `scripts/aggregate_three_rounds.py` — Computes 3-run mean and sample standard deviation.
- `results/` — Standardized 3-run downstream SQL execution outputs (`zeroshot_birdunion/`, `zeroshot_synlink/`, `macsql_birdunion/`, `dinsql_birdunion/`).
- `runs_and_results/` — Raw multi-round run outputs and run summaries.

## SQLite Databases

The SQLite `dev_database` directories are not bundled in this repository due to file size. Download them directly from the official releases and set their paths in `.env`:

- **BirdUnion (`BIRD_DB_ROOT`)**: Official BIRD development set SQLite databases.
- **SynLink (`SYNLINK_DB_ROOT`)**: Official OmniSQL SQLite databases.

## Quick Start

```bash
# 1. Configure API credentials
cp .env.template .env

# 2. Prepare prompts (requires SQLite databases under BIRD_DB_ROOT / SYNLINK_DB_ROOT)
python scripts/prepare_downstream_prompts.py --dataset birdunion --methods all
python scripts/prepare_downstream_prompts.py --dataset synlink --methods all

# 3. Run zero-shot or multi-stage evaluation
python scripts/text2sql_experiment.py --config configs/zeroshot_birdunion.yaml
python scripts/macsql_birdunion_experiment.py --config configs/macsql_birdunion.yaml
python scripts/dinsql_birdunion_experiment.py --config configs/dinsql_birdunion.yaml

# 4. Aggregate 3-run statistics
python scripts/aggregate_three_rounds.py
```
