# Final Downstream Text-to-SQL Table (Top-15-restricted, 3 runs, DeepSeek-V3.2)

All values are mean ± sample std over 3 independent runs; BirdUnion uses 227 queries with ≥3 gold tables, SynLink uses 728 queries with ≥3 gold tables.
Evaluation is Top-15-restricted: a prediction is incorrect if it references a table outside that query's top-15 candidate set. EX requires execution-result equality with the gold SQL; when both return empty sets, the prediction is correct only if it references all gold tables.

| Pipeline | Schema Input / Linker | BirdUnion EX (%) | BirdUnion CtxRed (%) | BirdUnion Tokens | SynLink EX (%) | SynLink CtxRed (%) | SynLink Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Zero-Shot | Full Schema | 23.49 ± 1.11 | -- | 127,587.4 ± 1.9 | OOM (>128K) | -- | >128K |
| Zero-Shot | CRED-SQL | 25.55 ± 1.17 | 96.95 | 4,125.3 ± 1.2 | 39.65 ± 0.29 | 99.46 | 3,169.8 ± 0.1 |
| Zero-Shot | CRUSH4SQL | 27.75 ± 0.44 | 97.19 | 3,805.6 ± 0.8 | 33.29 ± 0.08 | 99.43 | 3,314.8 ± 0.3 |
| Zero-Shot | MURRE | 28.19 ± 0.44 | 97.60 | 3,291.5 ± 0.8 | 42.58 ± 0.24 | 99.43 | 3,308.4 ± 0.2 |
| Zero-Shot | PPR-SQL | 28.63 ± 0.88 | 94.82 | 6,833.7 ± 0.2 | 49.18 ± 0.27 | 99.38 | 3,608.9 ± 0.2 |
| Zero-Shot | HippoRAG 2 | 25.55 ± 0.88 | 96.11 | 5,199.4 ± 0.2 | 42.63 ± 0.21 | 99.42 | 3,366.1 ± 0.2 |
| Zero-Shot | LinkAlign | 30.84 ± 1.17 | 96.79 | 4,352.8 ± 1.5 | 48.86 ± 0.48 | 99.44 | 3,229.5 ± 0.7 |
| Zero-Shot | CORE-T | 32.60 ± 0.88 | 96.76 | 4,353.3 ± 0.0 | 46.84 ± 0.24 | 99.45 | 3,188.1 ± 0.4 |
| Zero-Shot | GERT (Ours) | 34.36 ± 0.88 | 96.87 | 4,237.2 ± 0.6 | 51.19 ± 0.16 | 99.43 | 3,298.1 ± 0.3 |
| MAC-SQL | Native Selector (Full Schema) | 33.63 ± 1.78 | 0.00 | 138,097.2 ± 8.0 | -- | -- | -- |
| MAC-SQL | GERT (Ours) | 36.86 ± 0.92 | 96.87 | 7,077.7 ± 107.9 | -- | -- | -- |

## Data layout

- Zero-shot `BirdUnion` 227 queries: `e2e_generation/birdunion/run1..run3` (all methods, including `hipporag2.jsonl`)
- Zero-shot `SynLink` 728 queries: `e2e_generation/synlink/run1..run3` (all methods, including `hipporag2.jsonl`)
- MAC-SQL `BirdUnion` 227 queries:
  - round1: `macsql_runs/birdunion_run1`
  - round2: `macsql_runs/birdunion_run2`
  - round3: `macsql_runs/birdunion_run3`
- Machine-readable summary: `three_round_summary.json`
- Recompute summary: `python scripts/aggregate_three_rounds.py`
