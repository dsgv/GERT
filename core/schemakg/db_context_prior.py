"""Stage 2: Column-level max-similarity database-context prior and DB-aware PPR personalization."""

import math
from typing import Dict, List, Optional, Sequence, Set


def get_db_name(table_name: str) -> str:
    """Extract database identifier from a qualified `database_name.table_name` string."""
    return table_name.split(".", 1)[0]


def compute_db_context_zscores(
    db_max_scores: Dict[str, float],
    candidate_dbs: Sequence[str],
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Standardize column-level max-similarity scores across candidate databases.

    Implements Section 4.3:
        s_db(D_d, Q) = max_{c in C_d} cos(e_Q, e_c)
        z_db(D_d)    = (s_db(D_d, Q) - mean) / (std + eps)
    When |D_cand| <= 1, returns 0.0 so the mechanism reduces to standard PPR.
    """
    unique_dbs = list(dict.fromkeys(candidate_dbs))
    if len(unique_dbs) <= 1:
        return {d: 0.0 for d in unique_dbs}

    vals = [float(db_max_scores.get(d, 0.0)) for d in unique_dbs]
    mean_val = sum(vals) / len(vals)
    var_val = sum((v - mean_val) ** 2 for v in vals) / len(vals)
    std_val = math.sqrt(var_val)
    return {d: (float(db_max_scores.get(d, 0.0)) - mean_val) / (std_val + eps) for d in unique_dbs}


def build_db_aware_personalization(
    ordered_seeds: Sequence[str],
    db_zscores: Optional[Dict[str, float]] = None,
    mu: float = 0.20,
    lambda_prior: float = 0.8,
) -> Dict[str, float]:
    """Build L1-normalized sparse PPR personalization vector with rank decay and DB-context prior.

    Implements Equation (3):
        v_tilde_i = exp(-mu * l_i) * exp(lambda_prior * z_db(db(T_i)))  for T_i in T_seed
        v         = v_tilde / ||v_tilde||_1
    """
    if not ordered_seeds:
        return {}

    seen: Set[str] = set()
    unique_seeds: List[str] = []
    for seed in ordered_seeds:
        if seed not in seen:
            seen.add(seed)
            unique_seeds.append(seed)

    raw_weights: Dict[str, float] = {}
    for rank, table_name in enumerate(unique_seeds):
        decay_factor = math.exp(-mu * rank) if mu > 0 else 1.0
        if db_zscores and lambda_prior > 0:
            z_val = float(db_zscores.get(get_db_name(table_name), 0.0))
            prior_factor = math.exp(lambda_prior * z_val)
        else:
            prior_factor = 1.0
        raw_weights[table_name] = decay_factor * prior_factor

    total = sum(raw_weights.values())
    if total <= 0:
        uniform = 1.0 / len(unique_seeds)
        return {name: uniform for name in unique_seeds}
    return {name: w / total for name, w in raw_weights.items()}
