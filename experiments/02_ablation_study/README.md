# 02 Ablation Study

This directory contains the component ablation study (Table 3) evaluating GERT against three controlled variants sharing the same BGE-M3 embeddings and budget ($K=15$):

- `GERT (Full)`: Full framework ($k_s=20, \alpha=0.85, \mu=0.20, \beta=0.85, \lambda=0.8$).
- `w/o DB-Context Prior`: Removes the column-level max-similarity database prior ($\lambda=0$).
- `w/o Graph Propagation`: Removes PPR structural diffusion ($\beta=0$), reducing to dense retrieval.
- `w/o Seed Decay`: Replaces exponential seed-rank decay with uniform seed weights ($\mu=0$).

## Structure

- `01_component_ablation/run_component_ablation.py` — Runs the controlled ablation variants.
- `01_component_ablation/evaluate_component_ablation.py` — Evaluates Table Recall, Table CR, Precision, and F1.

## Quick Start

```bash
python experiments/02_ablation_study/01_component_ablation/run_component_ablation.py
python experiments/02_ablation_study/01_component_ablation/evaluate_component_ablation.py
```
