# 05 GERT Core Components

This directory contains the modular Python implementations of GERT's multi-database disambiguation, connectivity-guaranteed top-$K$ selection, and end-to-end retrieval suite.

## Structure

- `db_disambiguation.py` — Foreign-key graph loading, database-aware soft disambiguation, and fast within-database PPR utilities.
- `connectivity_selection.py` — Atomic minimum-hop bridge insertion for connectivity-guaranteed budgeted top-$K$ selection and `OutConn` verification.
- `run_gert_suite.py` — Runs the full GERT pipeline and component ablation variants using cached BGE-M3 table and column embeddings.

## Quick Start

```bash
python experiments/05_gert_components/run_gert_suite.py
```
