# 04 Mechanistic Analysis

This directory contains the mechanistic diagnostics (Section 5.7, Tables 6–9) analyzing how GERT recovers semantically missed gold tables and preserves foreign-key reachability.

## Structure

- `01_recovery_and_distance/` — Computes table-level missed-table recovery (`TableRecovery@K`), query-level coverage transitions (`QueryGain@K`, `QueryLoss@K`), and recovery stratified by shortest undirected foreign-key distance (1-hop, 2-hop, 3+ hops, N/A).
- `02_connectivity_experiment/` — Compares GERT's connectivity-guaranteed top-$K$ selection against `DR (BGE-M3)`, `Shortest Path`, and `Steiner Tree` on Table Recall, Table CR, and Output FK-Reachable Connectivity (`OutConn`).

## Quick Start

```bash
python experiments/04_mechanistic_analysis/01_recovery_and_distance/evaluate_recovery_and_stratification.py
python experiments/04_mechanistic_analysis/02_connectivity_experiment/run_connectivity_experiment.py
```
