# Core GERT Implementation

This package contains the core four-stage GERT framework (Algorithm 1 in the paper):

## `core/schemakg/`

- `schemakg_build.py` — Offline construction of the disjoint union of table-level foreign-key graphs and dense schema indexing in Neo4j.
- `db_context_prior.py` — **Stage 2**: Column-level max-similarity database-context prior ($z_{\text{db}}$) and sparse exponentially rank-decayed PPR personalization ($\mu=0.20, \lambda=0.8$).
- `schemakg_search_ppr.py` — **Stages 1–4**: End-to-end GERT retriever combining global dense seed localization ($k_s=20$), DB-aware foreign-key PPR ($\alpha=0.85$), $L_1$-normalized semantic-structural fusion ($\beta=0.85$), and connectivity-guaranteed top-$K$ selection.
- `connectivity_selection.py` — **Stage 4**: Atomic minimum-hop bridge insertion ensuring 100% intra-database foreign-key reachability under budget $K$.

## `core/pipeline/`

- `common.py` — Neo4j driver and environment configuration utilities.
- `kg_construction.py` — High-level schema graph construction pipeline.
- `retrieval.py` / `local_embedding.py` — Dense embedding clients (API and local).
- `result_parser.py` — Vector retrieval result parsing.
- `main_run.py` — Pipeline entry point.
