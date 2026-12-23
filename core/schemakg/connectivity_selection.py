"""Stage 4: Connectivity-guaranteed budgeted top-K table selection over foreign-key graphs."""

import heapq
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from core.schemakg.db_context_prior import get_db_name


def shortest_bridge_path(
    src: str,
    target_set: Set[str],
    adj: Dict[str, List[str]],
    scores: Dict[str, float],
) -> Optional[List[str]]:
    """Find the highest-scoring minimum-hop FK path from `src` to `target_set`.

    Uses Dijkstra over lexicographic cost (hop_count, -cumulative_bridge_score) and returns
    the list of newly required nodes (including `src` and intermediate bridges, excluding `target_set`),
    or None if `src` is unreachable from `target_set` in its database FK graph.
    """
    if src in target_set:
        return []

    pq: List[Tuple[int, float, str, List[str]]] = [(0, 0.0, src, [src])]
    best_cost: Dict[str, Tuple[int, float]] = {src: (0, 0.0)}

    while pq:
        hops, neg_score, u, path = heapq.heappop(pq)
        if (hops, neg_score) > best_cost.get(u, (10**9, 0.0)):
            continue
        for v in adj.get(u, []):
            if v in target_set:
                return path
            next_hops = hops + 1
            next_neg = neg_score - scores.get(v, 0.0)
            cand_cost = (next_hops, next_neg)
            if cand_cost < best_cost.get(v, (10**9, 0.0)):
                best_cost[v] = cand_cost
                heapq.heappush(pq, (next_hops, next_neg, v, path + [v]))

    return None


def connectivity_guaranteed_top_k(
    fused_scores: Dict[str, float],
    adj: Dict[str, List[str]],
    budget_k: int = 15,
) -> List[str]:
    """Select at most `budget_k` tables while strictly preserving intra-DB FK reachability.

    Implements Stage 4 of Algorithm 1: scans candidates in descending `fused_scores` order.
    Whenever candidate `u` is FK-reachable from already selected tables in `db(u)`, finds the
    highest-scoring minimum-hop bridge path `P*` and atomically inserts `Delta = P* \\ S_d`
    only if `|S_hat| + |Delta| <= budget_k`.
    """
    ranked_candidates = sorted(fused_scores.keys(), key=lambda n: fused_scores[n], reverse=True)
    selected: List[str] = []
    selected_set: Set[str] = set()
    selected_by_db: Dict[str, Set[str]] = defaultdict(set)

    for u in ranked_candidates:
        if len(selected) >= budget_k:
            break
        if u in selected_set:
            continue

        db = get_db_name(u)
        s_d = selected_by_db[db]
        if not s_d:
            delta = [u]
        else:
            bridge_nodes = shortest_bridge_path(u, s_d, adj, fused_scores)
            delta = [u] if bridge_nodes is None else bridge_nodes

        new_nodes = [n for n in delta if n not in selected_set]
        if len(selected) + len(new_nodes) <= budget_k:
            for n in new_nodes:
                selected.append(n)
                selected_set.add(n)
                selected_by_db[get_db_name(n)].add(n)

    return selected
