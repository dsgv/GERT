# 06 Hard Database-Routing Cascade Comparison

This directory evaluates hard single-database routing cascades followed by within-database PPR against GERT's global soft candidate pool (Section 5.4, Table 4).

## Compared Methods

- `Top1-Seed DB + PPR`: Hard-routes to the database of the rank-1 semantic seed, then runs within-DB PPR.
- `ColMax-DB + PPR`: Hard-routes to the database maximizing column-level similarity, then runs within-DB PPR.
- `LinkAlign-DB + PPR`: Hard-routes to LinkAlign's top-1 LLM-predicted database, then runs within-DB PPR.
- `GERT (Ours)`: Retains a global soft candidate pool with column-level max-similarity database prior, sparse rank-decayed PPR, and connectivity-guaranteed top-$K$ selection.

## Structure

- `run_cascade_ppr.py` — Runs all cascade baselines and GERT under identical BGE-M3 embeddings and FK graphs.
- `results/cascade_ppr_results.json` — Saved benchmark results (Top-1 DB-Acc, Table Recall, Table CR).

## Quick Start

```bash
python experiments/06_cascade_baseline/run_cascade_ppr.py
```
