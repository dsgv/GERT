# 01 Main Retrieval Benchmark

This directory contains scripts and baselines for the main multi-database table retrieval benchmark (Table 2) across **SpiderUnion** (263 multi-table queries, 876 tables), **BirdUnion** (1,170 multi-table queries, 597 tables), and **SynLink** (967 multi-table queries, 2,965 tables).

## Structure

- `run_main_experiments.py` — Runner for GERT and fixed-hop graph baselines.
- `baselines/` — Fixed-hop expansion baselines (`GERT_1hop.py`, `GERT_2hop.py`).
- `scripts/` — Evaluation scripts for Table Recall, Table CR, Precision, F1, and table-count stratification.
- `results/` — Per-method retrieval predictions for all 14 compared methods (`BM25`, `DR_BGE-M3`, `GERT_1hop`, `GERT_2hop`, `CRED-SQL`, `JAR`, `CRUSH4SQL`, `MURRE`, `LinkAlign`, `CORE-T`, `PPR-SQL`, `HippoRAG2`, `REaR`, `GERT`).

## Quick Start

```bash
python experiments/01_main_benchmark/run_main_experiments.py
python experiments/01_main_benchmark/scripts/evaluate_all_methods.py
```
