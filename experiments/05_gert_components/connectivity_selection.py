"""Connectivity-guaranteed budgeted top-K table selection over foreign-key graphs."""

import heapq
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from db_disambiguation import (
    OUTPUT_DIR,
    get_db,
    load_fk_graph,
    personalized_pagerank_fast,
    save_predictions,
    strict_name,
)

ARCHIVE_ROOT = REPO_ROOT / "experiments/01_main_benchmark/results"

BENCHMARKS = {
    "spider": {
        "name": "SpiderUnion",
        "schema_csv": REPO_ROOT / "data/spider/spider_union_schema_FK.csv",
        "seeds_json": ARCHIVE_ROOT / "spider_results/SpiderUnion_w_o_PPR.json",
    },
    "bird": {
        "name": "BirdUnion",
        "schema_csv": REPO_ROOT / "data/bird/bird_union_schema_FK.csv",
        "seeds_json": ARCHIVE_ROOT / "bird_results/BirdUnion_w_o_PPR.json",
    },
    "synlink": {
        "name": "SynLink",
        "schema_csv": REPO_ROOT / "data/SynLink/SynSQL_schema_csv_300.csv",
        "seeds_json": ARCHIVE_ROOT / "synlink_results/SynLink_w_o_PPR.json",
    },
}


def compute_fused_scores(
    seeds: List[str],
    adj: Dict[str, List[str]],
    db_tables: Dict[str, Set[str]],
    sp_dist: Dict[Tuple[str, str], int],
    alpha: float = 0.85,
    decay: float = 0.3,
    beta: float = 0.7,
    lambda_wpair: float = 3.0,
    lambda_wcov: float = 1.5,
    pair_decay: float = 0.2,
    use_sc: bool = True,
) -> Dict[str, float]:
    """Compute fused semantic-structural relevance scores."""
    if use_sc:
        w_coh = {s: math.exp(-pair_decay * i) for i, s in enumerate(seeds)}
        db_seeds: Dict[str, List[str]] = defaultdict(list)
        for s in seeds:
            db_seeds[get_db(s)].append(s)

        db_coherence: Dict[str, float] = {}
        for d, s_list in db_seeds.items():
            phi_wpair = 0.0
            m = len(s_list)
            for i in range(m):
                for j in range(i + 1, m):
                    dist = sp_dist.get((s_list[i], s_list[j]))
                    if dist is not None and dist > 0:
                        phi_wpair += math.sqrt(w_coh[s_list[i]] * w_coh[s_list[j]]) / dist
            db_size = max(len(db_tables.get(d, s_list)), 1)
            phi_wcov = sum(w_coh[s] for s in s_list) / math.sqrt(db_size)
            db_coherence[d] = 1.0 + lambda_wpair * math.log(1.0 + phi_wpair) + lambda_wcov * phi_wcov

        pers = {s: math.exp(-decay * i) * db_coherence[get_db(s)] for i, s in enumerate(seeds)}
    else:
        pers = {s: math.exp(-decay * i) for i, s in enumerate(seeds)}

    z = sum(pers.values())
    if z > 0:
        pers = {k: v / z for k, v in pers.items()}

    ppr_scores = personalized_pagerank_fast(seeds, adj, pers, alpha=alpha)
    ppr_tot = sum(ppr_scores.values())
    if ppr_tot > 0:
        ppr_scores = {k: v / ppr_tot for k, v in ppr_scores.items()}

    ret_scores = {s: 1.0 / (i + 1) for i, s in enumerate(seeds)}
    ret_tot = sum(ret_scores.values())
    if ret_tot > 0:
        ret_scores = {k: v / ret_tot for k, v in ret_scores.items()}

    all_nodes = set(ppr_scores.keys()) | set(ret_scores.keys())
    return {
        n: (1.0 - beta) * ret_scores.get(n, 0.0) + beta * ppr_scores.get(n, 0.0)
        for n in all_nodes
    }


def shortest_bridge_path(
    src: str,
    target_set: Set[str],
    adj: Dict[str, List[str]],
    scores: Dict[str, float],
) -> Optional[List[str]]:
    """
    Find minimum-hop FK path from `src` to any node in `target_set`.
    Among equal-length shortest paths, prefer intermediate bridge nodes with higher fused score.
    Returns list of NEW nodes to add (including `src` and intermediate bridges, excluding `target_set`).
    """
    if src in target_set:
        return []
    # Dijkstra with lexicographic cost: (hop_count, -sum_bridge_score)
    pq: List[Tuple[int, float, str, List[str]]] = [(0, 0.0, src, [src])]
    best_hops: Dict[str, Tuple[int, float]] = {src: (0, 0.0)}

    while pq:
        hops, neg_sc, u, path = heapq.heappop(pq)
        if (hops, neg_sc) > best_hops.get(u, (10**9, 0.0)):
            continue
        for v in adj.get(u, []):
            if v in target_set:
                return path  # path contains src + all intermediate bridges
            nh = hops + 1
            n_neg = neg_sc - scores.get(v, 0.0)
            prev = best_hops.get(v)
            if prev is None or (nh, n_neg) < prev:
                best_hops[v] = (nh, n_neg)
                heapq.heappush(pq, (nh, n_neg, v, path + [v]))
    return None


def select_connected_topk(
    fused: Dict[str, float],
    adj: Dict[str, List[str]],
    top_k: int = 15,
    mode: str = "reachable",
) -> List[str]:
    """
    Stage 4: Connectivity-Guaranteed Budgeted Subgraph Selection.

    Iterates candidates in descending order of fused relevance score:
      - First table of a DB d is added directly if budget allows.
      - Any subsequent table u of DB d is ONLY added atomically together with its
        minimum-hop, max-score FK bridge path to the already-selected tables of DB d
        (provided the entire bridge path fits within remaining budget K).
      - Mode:
          * "reachable": if u lies in a disconnected FK component of DB d (no path in DDL),
                         allow adding u (preserves recall on isolated / missing-FK tables),
                         while 100% guaranteeing connectivity among all FK-reachable tables per DB.
          * "strict"   : reject any u that has no FK path to DB d's primary anchor component,
                         guaranteeing 100% strict single connected component per DB in Top-K.
    """
    ranked = [n for n, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
    selected: List[str] = []
    selected_set: Set[str] = set()
    db_selected: Dict[str, Set[str]] = defaultdict(set)

    for u in ranked:
        if len(selected) >= top_k:
            break
        if u in selected_set:
            continue

        d = get_db(u)
        existing_in_db = db_selected[d]

        if not existing_in_db:
            selected.append(u)
            selected_set.add(u)
            existing_in_db.add(u)
            continue

        # Try to connect u to existing_in_db via minimum-hop FK bridge path
        new_nodes = shortest_bridge_path(u, existing_in_db, adj, fused)
        if new_nodes is not None:
            # Atomic path insertion: add u + all missing intermediate bridge tables together
            if len(selected) + len(new_nodes) <= top_k:
                for node in new_nodes:
                    if node not in selected_set:
                        selected.append(node)
                        selected_set.add(node)
                        existing_in_db.add(node)
        else:
            # u is in a disconnected DDL component of DB d
            if mode == "reachable":
                if len(selected) + 1 <= top_k:
                    selected.append(u)
                    selected_set.add(u)
                    existing_in_db.add(u)
            # In "strict" mode, skip u to guarantee 1 connected component per DB

    return selected


def check_connectivity_metrics(
    pred_k: List[str],
    gold_tables: List[str],
    adj: Dict[str, List[str]],
) -> Tuple[bool, bool, bool]:
    """
    Returns:
      1) gold_conn   : Paper Table 9 Conn@K (all gold tables in pred_k AND connected in induced subgraph)
      2) reach_conn  : Every pair of selected tables in the same DB that are FK-reachable in G
                       are also connected INSIDE the induced subgraph of pred_k (no missing bridges!)
      3) strict_conn : Every DB present in pred_k forms strictly ONE connected component in pred_k
    """
    # Build strict-normalized adjacency for paper-compatible gold_conn check
    pred_set = set(pred_k)
    pred_strict = {strict_name(p) for p in pred_k}
    gold_strict = {strict_name(g) for g in gold_tables}

    # 1) Gold induced connectivity (Conn@K)
    if not (gold_strict <= pred_strict):
        gold_conn = False
    elif len(gold_strict) <= 1:
        gold_conn = True
    else:
        # Map strict -> raw in pred_k
        strict_to_raw = {strict_name(p): p for p in pred_k}
        gold_raw = [strict_to_raw[g] for g in gold_strict if g in strict_to_raw]
        if len(gold_raw) != len(gold_strict):
            gold_conn = False
        else:
            vis = {gold_raw[0]}
            q = deque([gold_raw[0]])
            while q:
                u = q.popleft()
                for v in adj.get(u, []):
                    if v in pred_set and v not in vis:
                        vis.add(v)
                        q.append(v)
            gold_conn = all(gr in vis for gr in gold_raw)

    # 2) & 3) Within-DB output connectivity
    by_db: Dict[str, List[str]] = defaultdict(list)
    for p in pred_k:
        by_db[get_db(p)].append(p)

    reach_conn = True
    strict_conn = True
    for d, nodes in by_db.items():
        if len(nodes) <= 1:
            continue
        node_set = set(nodes)
        # Connected components in INDUCED subgraph pred_k
        induced_comp: Dict[str, int] = {}
        cid = 0
        for start in nodes:
            if start in induced_comp:
                continue
            cid += 1
            q = deque([start])
            induced_comp[start] = cid
            while q:
                u = q.popleft()
                for v in adj.get(u, []):
                    if v in node_set and v not in induced_comp:
                        induced_comp[v] = cid
                        q.append(v)
        if cid > 1:
            strict_conn = False
            # Check if any two nodes in different induced components are actually reachable in full G
            full_comp: Dict[str, int] = {}
            fcid = 0
            for start in nodes:
                if start in full_comp:
                    continue
                fcid += 1
                q = deque([start])
                full_comp[start] = fcid
                while q:
                    u = q.popleft()
                    for v in adj.get(u, []):
                        if v not in full_comp:
                            full_comp[v] = fcid
                            q.append(v)
            # If two nodes share full_comp but have different induced_comp -> broken bridge!
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    if full_comp[nodes[i]] == full_comp[nodes[j]] and induced_comp[nodes[i]] != induced_comp[nodes[j]]:
                        reach_conn = False
                        break
                if not reach_conn:
                    break
        if not reach_conn:
            break

    return gold_conn, reach_conn, strict_conn


def evaluate_all(rows: List[dict], preds: List[List[str]], adj: Dict[str, List[str]], k: int = 15) -> dict:
    recs, crs, precs, f1s = [], [], [], []
    gold_conns, reach_conns, strict_conns = [], [], []
    for row, pred in zip(rows, preds):
        pred_k = pred[:k]
        gold = row["gold_schema"]
        gold_s = {strict_name(g) for g in gold}
        pred_s = {strict_name(p) for p in pred_k}
        hits = len(gold_s & pred_s)
        rec = hits / len(gold_s)
        prec = hits / len(pred_s) if pred_s else 0.0
        cr = 1.0 if gold_s <= pred_s else 0.0
        f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
        gc, rc, sc = check_connectivity_metrics(pred_k, gold, adj)
        recs.append(rec)
        crs.append(cr)
        precs.append(prec)
        f1s.append(f1)
        gold_conns.append(float(gc))
        reach_conns.append(float(rc))
        strict_conns.append(float(sc))
    return {
        "Rec": mean(recs) * 100,
        "CR": mean(crs) * 100,
        "Conn": mean(gold_conns) * 100,
        "ReachConn": mean(reach_conns) * 100,
        "StrictConn": mean(strict_conns) * 100,
        "Prec": mean(precs) * 100,
        "F1": mean(f1s) * 100,
    }


def main():
    for key in ["spider", "bird", "synlink"]:
        cfg = BENCHMARKS[key]
        adj, db_tables, sp_dist = load_fk_graph(cfg["schema_csv"])
        rows = json.loads(cfg["seeds_json"].read_text(encoding="utf-8"))
        print(f"\n==================== {cfg['name']} ({len(rows)} queries, K=15) ====================")

        # Precompute fused scores once per query for Baseline GERT & SC-GERT v2
        base_fused = [
            compute_fused_scores(r["pred_schema"][:20], adj, db_tables, sp_dist, use_sc=False)
            for r in rows
        ]
        sc_fused = [
            compute_fused_scores(
                r["pred_schema"][:20], adj, db_tables, sp_dist,
                lambda_wpair=3.0, lambda_wcov=1.5, use_sc=True,
            )
            for r in rows
        ]

        configs = [
            ("Baseline GERT (Top-K)", base_fused, lambda f: [n for n, _ in sorted(f.items(), key=lambda x: x[1], reverse=True)[:20]]),
            ("SC-GERT v2 (Top-K)", sc_fused, lambda f: [n for n, _ in sorted(f.items(), key=lambda x: x[1], reverse=True)[:20]]),
            ("SC-GERT v2 + ConnGuarantee (Reachable)", sc_fused, lambda f: select_connected_topk(f, adj, top_k=15, mode="reachable")),
            ("SC-GERT v2 + ConnGuarantee (Strict)", sc_fused, lambda f: select_connected_topk(f, adj, top_k=15, mode="strict")),
        ]

        header = (
            f"{'Method':<40} | {'Rec':>6} | {'CR':>6} | {'Conn@15':>7} | {'ReachOK':>7} | {'StrictOK':>8} | {'Prec':>6} | {'F1':>6}"
        )
        print(header)
        print("-" * len(header))

        for name, fused_list, sel_fn in configs:
            t0 = time.perf_counter()
            preds = [sel_fn(f) for f in fused_list]
            dt_ms = (time.perf_counter() - t0) * 1000.0 / len(rows)
            m = evaluate_all(rows, preds, adj, k=15)
            print(
                f"{name:<40} | {m['Rec']:6.2f} | {m['CR']:6.2f} | {m['Conn']:7.2f} | {m['ReachConn']:7.2f} | {m['StrictConn']:8.2f} "
                f"| {m['Prec']:6.2f} | {m['F1']:6.2f}  (+{dt_ms:.2f}ms/q)"
            )
            if name == "SC-GERT v2 + ConnGuarantee (Reachable)":
                save_predictions(rows, preds, OUTPUT_DIR / f"{key}_sc_gert_conn_reachable.json")
            elif name == "SC-GERT v2 + ConnGuarantee (Strict)":
                save_predictions(rows, preds, OUTPUT_DIR / f"{key}_sc_gert_conn_strict.json")


if __name__ == "__main__":
    main()
