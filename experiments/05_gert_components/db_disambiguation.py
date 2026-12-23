"""Database-aware soft disambiguation and PPR propagation utilities for GERT."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_CSV = REPO_ROOT / "data/bird/bird_union_schema_FK.csv"
DEFAULT_SEEDS_JSON = (
    REPO_ROOT
    / "experiments/02_ablation_study/01_component_ablation/predictions_new/bird/without_graph.json"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def strict_name(value: str) -> str:
    name = str(value).split("(", 1)[0].strip().lower()
    name = re.sub(r"[.\s]+", "_", name)
    return name.strip("_")


def get_db(table_name: str) -> str:
    return table_name.split(".", 1)[0]


def load_fk_graph(csv_path: Path):
    """Load undirected table-level FK graph and per-DB table inventory from schema CSV."""
    edges = set()
    db_tables: Dict[str, Set[str]] = defaultdict(set)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            db = row["db_name"].strip()
            tbl = row["table_name"].strip()
            if not db or not tbl:
                continue
            u = f"{db}.{tbl}"
            db_tables[db].add(u)
            fk = (row.get("foreign_key_ref") or "").strip()
            if fk and "." in fk:
                parts = fk.split(".")
                if len(parts) == 2:
                    ref_t = f"{db}.{parts[0].strip()}"
                    if ref_t != u:
                        edges.add((u, ref_t))
                        edges.add((ref_t, u))
                        db_tables[db].add(ref_t)
    adj: Dict[str, List[str]] = defaultdict(list)
    adj_set: Dict[str, Set[str]] = defaultdict(set)
    for u, v in edges:
        adj_set[u].add(v)
    for u, nbrs in adj_set.items():
        adj[u] = sorted(nbrs)

    # Precompute all-pairs shortest path distances within each DB's FK graph
    sp_dist: Dict[Tuple[str, str], int] = {}
    for db, tables in db_tables.items():
        for src in tables:
            q = deque([(src, 0)])
            vis = {src: 0}
            while q:
                u, d = q.popleft()
                for v in adj.get(u, []):
                    if v not in vis:
                        vis[v] = d + 1
                        q.append((v, d + 1))
            for dst, d in vis.items():
                if src != dst:
                    sp_dist[(src, dst)] = d

    return adj, db_tables, sp_dist


def personalized_pagerank_fast(
    seeds: List[str],
    adj: Dict[str, List[str]],
    pers: Dict[str, float],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Exact PPR over the union of connected components containing seeds."""
    comp_nodes = set(seeds)
    q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in comp_nodes:
                comp_nodes.add(v)
                q.append(v)
    nodes = sorted(comp_nodes)
    v = {n: pers.get(n, 0.0) for n in nodes}
    s = sum(v.values())
    if s <= 0:
        return {n: 0.0 for n in nodes}
    for n in nodes:
        v[n] /= s

    deg = {u: len(adj.get(u, [])) for u in nodes}
    r = {n: v[n] for n in nodes}
    for _ in range(max_iter):
        r_new = {n: (1.0 - alpha) * v[n] for n in nodes}
        dangling = 0.0
        for i in nodes:
            di = deg[i]
            if di == 0:
                dangling += r[i]
                continue
            share = alpha * r[i] / di
            for j in adj[i]:
                r_new[j] += share
        if dangling > 0:
            for j in nodes:
                r_new[j] += alpha * dangling * v[j]
        diff = sum(abs(r_new[n] - r[n]) for n in nodes)
        r = r_new
        if diff < tol:
            break
    return r


def run_baseline_gert(
    seeds: List[str],
    adj: Dict[str, List[str]],
    top_k: int = 20,
    alpha: float = 0.85,
    decay: float = 0.3,
    beta: float = 0.7,
) -> List[str]:
    weights = [math.exp(-decay * i) for i in range(len(seeds))]
    z = sum(weights)
    pers = {s: weights[i] / z for i, s in enumerate(seeds)}

    ppr_scores = personalized_pagerank_fast(seeds, adj, pers, alpha=alpha)
    ppr_tot = sum(ppr_scores.values())
    if ppr_tot > 0:
        ppr_scores = {k: v / ppr_tot for k, v in ppr_scores.items()}

    ret_scores = {s: 1.0 / (i + 1) for i, s in enumerate(seeds)}
    ret_tot = sum(ret_scores.values())
    if ret_tot > 0:
        ret_scores = {k: v / ret_tot for k, v in ret_scores.items()}

    all_nodes = set(ppr_scores.keys()) | set(ret_scores.keys())
    fused = {
        n: (1.0 - beta) * ret_scores.get(n, 0.0) + beta * ppr_scores.get(n, 0.0)
        for n in all_nodes
    }
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [n for n, _ in ranked[:top_k]]


def run_cascade_baseline(
    seeds: List[str],
    adj: Dict[str, List[str]],
    db_tables: Dict[str, Set[str]],
    top_m_dbs: int = 1,
    top_k: int = 20,
    alpha: float = 0.85,
    decay: float = 0.3,
    beta: float = 0.7,
) -> List[str]:
    """
    Cascade baseline (requested by R2 O3 & R3 D1):
    Stage 1: Predict top-M database(s) by aggregated seed weights.
    Stage 2: Run within-DB PPR + score fusion inside the selected DB(s).
             (If selected DBs have fewer than top_k tables, pad with remaining ranked tables.)
    """
    db_scores: Dict[str, float] = defaultdict(float)
    for i, s in enumerate(seeds):
        db_scores[get_db(s)] += math.exp(-decay * i)
    ranked_dbs = [d for d, _ in sorted(db_scores.items(), key=lambda x: x[1], reverse=True)]
    selected_dbs = set(ranked_dbs[:top_m_dbs])

    # Run PPR only on seeds from selected DBs
    sel_seeds = [s for s in seeds if get_db(s) in selected_dbs]
    if not sel_seeds:
        return seeds[:top_k]

    pers = {s: math.exp(-decay * i) for i, s in enumerate(seeds) if get_db(s) in selected_dbs}
    ppr_scores = personalized_pagerank_fast(sel_seeds, adj, pers, alpha=alpha)
    ppr_tot = sum(ppr_scores.values())
    if ppr_tot > 0:
        ppr_scores = {k: v / ppr_tot for k, v in ppr_scores.items()}

    ret_scores = {s: 1.0 / (i + 1) for i, s in enumerate(seeds) if get_db(s) in selected_dbs}
    ret_tot = sum(ret_scores.values())
    if ret_tot > 0:
        ret_scores = {k: v / ret_tot for k, v in ret_scores.items()}

    # Include all tables from selected DBs (even isolated ones in that DB)
    sel_nodes = set(ppr_scores.keys()) | set(ret_scores.keys())
    for d in selected_dbs:
        sel_nodes |= db_tables.get(d, set())

    fused = {
        n: (1.0 - beta) * ret_scores.get(n, 0.0) + beta * ppr_scores.get(n, 0.0)
        for n in sel_nodes
    }
    ranked = [n for n, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
    # Pad up to top_k with remaining seeds if needed
    seen = set(ranked)
    for s in seeds:
        if len(ranked) >= top_k:
            break
        if s not in seen:
            ranked.append(s)
            seen.add(s)
    return ranked[:top_k]


def run_sc_gert(
    seeds: List[str],
    adj: Dict[str, List[str]],
    db_tables: Dict[str, Set[str]],
    sp_dist: Dict[Tuple[str, str], int],
    top_k: int = 20,
    alpha: float = 0.85,
    decay: float = 0.3,
    beta: float = 0.7,
    lambda_pair: float = 1.5,
    lambda_cov: float = 1.0,
    lambda_cnt: float = 0.5,
    db_boost_on_fusion: float = 0.0,
    include_same_db_isolated: bool = False,
) -> List[str]:
    """Run database-aware soft disambiguation with within-database PPR."""
    db_seeds: Dict[str, List[str]] = defaultdict(list)
    for s in seeds:
        db_seeds[get_db(s)].append(s)

    db_coherence: Dict[str, float] = {}
    for d, s_list in db_seeds.items():
        # Pairwise inverse FK shortest-path distance among seeds in DB d
        phi_pair = 0.0
        m = len(s_list)
        for i in range(m):
            for j in range(i + 1, m):
                dist = sp_dist.get((s_list[i], s_list[j]))
                if dist is not None and dist > 0:
                    phi_pair += 1.0 / dist

        db_size = max(len(db_tables.get(d, s_list)), 1)
        phi_cov = m / db_size
        phi_cnt = math.log(1.0 + max(0, m - 1))

        g_d = (
            1.0
            + lambda_pair * math.log(1.0 + phi_pair)
            + lambda_cov * phi_cov
            + lambda_cnt * phi_cnt
        )
        db_coherence[d] = g_d

    # Modulated personalization vector
    pers: Dict[str, float] = {}
    for i, s in enumerate(seeds):
        d = get_db(s)
        pers[s] = math.exp(-decay * i) * db_coherence[d]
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

    # Optional: give a small DB-level prior to same-DB isolated tables (tables without FK edges)
    if include_same_db_isolated:
        for d in db_seeds:
            all_nodes |= db_tables.get(d, set())

    # Optional: DB-level prior mass from normalized modulated personalization
    db_prior: Dict[str, float] = defaultdict(float)
    for s, w in pers.items():
        db_prior[get_db(s)] += w

    fused: Dict[str, float] = {}
    for n in all_nodes:
        base_f = (1.0 - beta) * ret_scores.get(n, 0.0) + beta * ppr_scores.get(n, 0.0)
        if db_boost_on_fusion > 0.0:
            d = get_db(n)
            db_size = max(len(db_tables.get(d, {n})), 1)
            # Uniform DB-level back-off score proportional to DB confidence / DB size
            base_f = (1.0 - db_boost_on_fusion) * base_f + db_boost_on_fusion * (
                db_prior.get(d, 0.0) / db_size
            )
        fused[n] = base_f

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [n for n, _ in ranked[:top_k]]


def evaluate(rows: List[dict], preds: List[List[str]], k: int = 15) -> dict:
    recalls, crs, precs, f1s = [], [], [], []
    by_n: Dict[str, List[float]] = defaultdict(list)
    wrong_db_slots_all = []
    wrong_db_slots_fail = []

    for row, pred in zip(rows, preds):
        gold_s = {strict_name(g) for g in row["gold_schema"]}
        pred_k = pred[:k]
        pred_s = {strict_name(p) for p in pred_k}
        hits = len(gold_s & pred_s)
        rec = hits / len(gold_s)
        prec = hits / len(pred_s) if pred_s else 0.0
        cr = 1.0 if gold_s <= pred_s else 0.0
        f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
        recalls.append(rec)
        crs.append(cr)
        precs.append(prec)
        f1s.append(f1)

        b = str(len(gold_s)) if len(gold_s) <= 3 else "4+"
        by_n[b].append(cr)

        gold_db = row["db_id"]
        w_slots = sum(1 for p in pred_k if get_db(p) != gold_db)
        wrong_db_slots_all.append(w_slots)
        if cr < 1.0:
            wrong_db_slots_fail.append(w_slots)

    return {
        "Rec": mean(recalls),
        "CR": mean(crs),
        "Prec": mean(precs),
        "F1": mean(f1s),
        "CR_1": mean(by_n["1"]),
        "CR_2": mean(by_n["2"]),
        "CR_3": mean(by_n["3"]),
        "CR_4+": mean(by_n["4+"]),
        "WrongDB_Slots": mean(wrong_db_slots_all),
        "Recovered_Fail_Count": int(round((1.0 - mean(crs)) * len(rows))),
    }


def save_predictions(rows: List[dict], preds: List[List[str]], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for row, pred in zip(rows, preds):
        new_row = dict(row)
        new_row["pred_schema"] = pred
        out_rows.append(new_row)
    out_path.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--save", action="store_true", help="Save best SC-GERT predictions JSON")
    args = parser.parse_args()

    adj, db_tables, sp_dist = load_fk_graph(DEFAULT_SCHEMA_CSV)
    rows = json.loads(DEFAULT_SEEDS_JSON.read_text(encoding="utf-8"))
    print(f"Loaded {len(rows)} BirdUnion queries | Evaluating at K={args.k}\n")

    configs = [
        ("Dense-Only (w/o Graph)", lambda s: s[:20]),
        ("Cascade Top-1 DB + PPR", lambda s: run_cascade_baseline(s, adj, db_tables, top_m_dbs=1)),
        ("Cascade Top-2 DB + PPR", lambda s: run_cascade_baseline(s, adj, db_tables, top_m_dbs=2)),
        ("Baseline GERT (mu=0.3)", lambda s: run_baseline_gert(s, adj, decay=0.3, beta=0.7)),
        (
            "SC-GERT (pair=1.5, cov=1.0, cnt=0.5)",
            lambda s: run_sc_gert(
                s, adj, db_tables, sp_dist, decay=0.3, beta=0.7,
                lambda_pair=1.5, lambda_cov=1.0, lambda_cnt=0.5,
            ),
        ),
        (
            "SC-GERT (pair=2.5, cov=2.0, cnt=1.0)",
            lambda s: run_sc_gert(
                s, adj, db_tables, sp_dist, decay=0.3, beta=0.7,
                lambda_pair=2.5, lambda_cov=2.0, lambda_cnt=1.0,
            ),
        ),
        (
            "SC-GERT (mu=0.2, pair=2.5, cov=2.0, cnt=1.0)",
            lambda s: run_sc_gert(
                s, adj, db_tables, sp_dist, decay=0.2, beta=0.7,
                lambda_pair=2.5, lambda_cov=2.0, lambda_cnt=1.0,
            ),
        ),
        (
            "SC-GERT + SameDB-Backoff (mu=0.2, pair=2.5, cov=2.0, db_b=0.15)",
            lambda s: run_sc_gert(
                s, adj, db_tables, sp_dist, decay=0.2, beta=0.7,
                lambda_pair=2.5, lambda_cov=2.0, lambda_cnt=1.0,
                db_boost_on_fusion=0.15, include_same_db_isolated=True,
            ),
        ),
        (
            "SC-GERT + SameDB-Backoff (mu=0.15, pair=3.0, cov=3.0, db_b=0.20)",
            lambda s: run_sc_gert(
                s, adj, db_tables, sp_dist, decay=0.15, beta=0.7,
                lambda_pair=3.0, lambda_cov=3.0, lambda_cnt=1.0,
                db_boost_on_fusion=0.20, include_same_db_isolated=True,
            ),
        ),
    ]

    header = f"{'Method':<62} | {'Rec':>6} | {'CR':>6} | {'Prec':>6} | {'F1':>6} | {'1T':>5} | {'2T':>5} | {'3T':>5} | {'4+T':>5} | {'WDB':>4}"
    print(header)
    print("-" * len(header))

    best_name, best_cr, best_preds = None, -1.0, None
    for name, fn in configs:
        preds = [fn(row["pred_schema"][:20]) for row in rows]
        m = evaluate(rows, preds, k=args.k)
        print(
            f"{name:<62} | {m['Rec']*100:6.2f} | {m['CR']*100:6.2f} | {m['Prec']*100:6.2f} | {m['F1']*100:6.2f} "
            f"| {m['CR_1']*100:5.1f} | {m['CR_2']*100:5.1f} | {m['CR_3']*100:5.1f} | {m['CR_4+']*100:5.1f} | {m['WrongDB_Slots']:4.1f}"
        )
        if name.startswith("SC-GERT") and m["CR"] > best_cr:
            best_cr = m["CR"]
            best_name = name
            best_preds = preds

    if args.save and best_preds is not None:
        out_file = OUTPUT_DIR / "bird_sc_gert.json"
        save_predictions(rows, best_preds, out_file)
        print(f"\nSaved best SC-GERT ({best_name}) predictions to: {out_file}")


if __name__ == "__main__":
    main()
