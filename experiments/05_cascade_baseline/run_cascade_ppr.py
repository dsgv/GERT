#!/usr/bin/env python3
"""Compare hard single-database routing cascades (+ within-DB PPR) against GERT's global soft pool."""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean
from typing import Dict, List, Set

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.schemakg import (
    build_db_aware_personalization,
    compute_db_context_zscores,
    connectivity_guaranteed_top_k,
)

CACHE_ROOT = Path(os.getenv("GERT_EMBED_CACHE_ROOT", str(HERE / "cache")))
BASELINE_ROOT = REPO / "experiments" / "01_main_benchmark" / "results"

DATASETS = [
    ("spider", "SpiderUnion", REPO / "data/spider/spider_union_schema_FK.csv", REPO / "data/spider/murre_spider_dev.json", BASELINE_ROOT / "LinkAlign/LinkAlign_SpiderUnion_run1.json"),
    ("bird", "BirdUnion", REPO / "data/bird/bird_union_schema_FK.csv", REPO / "data/bird/murre_bird_dev.json", BASELINE_ROOT / "LinkAlign/LinkAlign_BirdUnion_run1.json"),
    ("synlink", "SynLink", REPO / "data/SynLink/SynSQL_schema_csv_300.csv", REPO / "data/SynLink/Formal_moderate_1k_gd.json", BASELINE_ROOT / "LinkAlign/LinkAlign_SynLink_run1.json"),
]


def strict_name(value: str) -> str:
    name = str(value).split("(", 1)[0].strip().lower()
    name = re.sub(r"[.\s]+", "_", name)
    return name.strip("_")


def get_gold_set(row: dict) -> Set[str]:
    gs = row.get("gold_schema", row.get("schema_link", row.get("schema_routing", [])))
    if isinstance(gs, dict):
        return {strict_name(k) for k in gs.keys()}
    return {strict_name(k) for k in gs}


def get_db(table_id: str) -> str:
    return table_id.split(".", 1)[0].strip().lower() if "." in table_id else ""


def load_fk_graph(csv_path: Path) -> Dict[str, List[str]]:
    """Load undirected table-level FK adjacency list from schema CSV."""
    adj_set: Dict[str, Set[str]] = defaultdict(set)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            db = (row.get("db_name") or "").strip()
            tbl = (row.get("table_name") or "").strip()
            fk = (row.get("foreign_key_ref") or "").strip()
            if not db or not tbl or "." not in fk:
                continue
            parts = fk.split(".")
            if len(parts) == 2:
                u = f"{db}.{tbl}"
                v = f"{db}.{parts[0].strip()}"
                if u != v:
                    adj_set[u].add(v)
                    adj_set[v].add(u)
    return {u: sorted(nbrs) for u, nbrs in adj_set.items()}


def personalized_pagerank_comp(
    seeds: List[str],
    adj: Dict[str, List[str]],
    pers: Dict[str, float],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Sparse PPR over connected components reachable from `seeds`."""
    comp_nodes = set(seeds)
    q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in comp_nodes:
                comp_nodes.add(v)
                q.append(v)
    nodes = sorted(comp_nodes)
    v_vec = {n: pers.get(n, 0.0) for n in nodes}
    s = sum(v_vec.values())
    if s <= 0:
        return {n: 0.0 for n in nodes}
    v_vec = {n: w / s for n, w in v_vec.items()}

    deg = {u: len(adj.get(u, [])) for u in nodes}
    r = dict(v_vec)
    for _ in range(max_iter):
        r_new = {n: (1.0 - alpha) * v_vec[n] for n in nodes}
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
                r_new[j] += alpha * dangling * v_vec[j]
        if sum(abs(r_new[n] - r[n]) for n in nodes) < tol:
            r = r_new
            break
        r = r_new
    return r


def run_gert_variant(
    seeds: List[str],
    adj: Dict[str, List[str]],
    db_zscores: Dict[str, float],
    lam: float = 0.8,
    decay: float = 0.20,
    beta: float = 0.85,
    alpha: float = 0.85,
    k: int = 15,
    use_conn: bool = True,
) -> List[str]:
    """Run GERT Stages 2-4 using core.schemakg components."""
    pers = build_db_aware_personalization(seeds, db_zscores=db_zscores, mu=decay, lambda_prior=lam)
    ppr = personalized_pagerank_comp(seeds, adj, pers, alpha=alpha)
    ppr_tot = sum(ppr.values())
    if ppr_tot > 0:
        ppr = {n: w / ppr_tot for n, w in ppr.items()}

    ret = {s: 1.0 / (i + 1) for i, s in enumerate(seeds)}
    ret_tot = sum(ret.values())
    if ret_tot > 0:
        ret = {n: w / ret_tot for n, w in ret.items()}

    all_nodes = set(ppr.keys()) | set(ret.keys())
    fused = {n: (1.0 - beta) * ret.get(n, 0.0) + beta * ppr.get(n, 0.0) for n in all_nodes}
    if use_conn:
        return connectivity_guaranteed_top_k(fused, adj, budget_k=k)
    return sorted(fused.keys(), key=lambda n: fused[n], reverse=True)[:k]


def compute_db_prior_z(
    seeds: List[str],
    q_vec: np.ndarray,
    c_emb: np.ndarray,
    db_col_idxs: Dict[str, List[int]],
) -> Dict[str, float]:
    """Compute column-level max-similarity z-scores over candidate databases."""
    cand_dbs = list(dict.fromkeys(s.split(".", 1)[0] for s in seeds))
    db_max: Dict[str, float] = {}
    for db in cand_dbs:
        idxs = db_col_idxs.get(db, [])
        db_max[db] = float(np.max(c_emb[idxs] @ q_vec)) if idxs else 0.0
    return compute_db_context_zscores(db_max, cand_dbs)


def extract_linkalign_db(la_row: dict) -> str:
    preds = la_row.get("pred_schema_link", la_row.get("pred_schema", la_row.get("pred_schema_routing", [])))
    for t in preds[:15]:
        if "." in t:
            return get_db(t)
    return ""


def within_db_ppr(
    target_db: str,
    q_sims: np.ndarray,
    table_order: List[str],
    adj: Dict[str, List[str]],
    ks: int = 20,
    k: int = 15,
) -> List[str]:
    """Hard single-database retrieval + PPR + connectivity-guaranteed top-K within target_db."""
    db_indices = [idx for idx, tid in enumerate(table_order) if get_db(tid) == target_db]
    if not db_indices:
        return []
    db_indices.sort(key=lambda idx: float(q_sims[idx]), reverse=True)
    db_seeds = [table_order[idx] for idx in db_indices[:ks]]
    z_zero = {target_db: 0.0}
    pred = run_gert_variant(db_seeds, adj, z_zero, lam=0.0, decay=0.20, beta=0.85, k=k, use_conn=True)
    return [t for t in pred if get_db(t) == target_db][:k]


def eval_preds(golds: List[Set[str]], preds: List[List[str]], db_hits: List[int]) -> Dict[str, float]:
    recs, crs, precs, f1s = [], [], [], []
    for gt, p in zip(golds, preds):
        p_cut = p[:15]
        ps = {strict_name(t) for t in p_cut}
        hit = len(gt & ps)
        rec = hit / len(gt)
        cr = 1.0 if gt <= ps else 0.0
        prec = hit / max(len(p_cut), 1)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        recs.append(rec)
        crs.append(cr)
        precs.append(prec)
        f1s.append(f1)
    return {
        "n": len(golds),
        "db_acc": round(mean(db_hits) * 100, 2) if db_hits else None,
        "recall": round(mean(recs) * 100, 2),
        "cr": round(mean(crs) * 100, 2),
        "precision": round(mean(precs) * 100, 2),
        "f1": round(mean(f1s) * 100, 2),
    }


def main() -> None:
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for key, name, schema_csv, q_path, la_path in DATASETS:
        adj = load_fk_graph(schema_csv)
        npz = np.load(CACHE_ROOT / key / "live_embeddings.npz")
        t_emb, c_emb, q_emb = npz["t_emb"], npz["c_emb"], npz["q_emb"]
        table_order = json.loads((CACHE_ROOT / key / "table_order.json").read_text(encoding="utf-8"))
        rows = json.loads(q_path.read_text(encoding="utf-8"))
        la_rows = json.loads(la_path.read_text(encoding="utf-8")) if la_path.exists() else []

        db_col_idxs: Dict[str, List[int]] = defaultdict(list)
        col_idx = 0
        with schema_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                db = (row.get("db_name") or "").strip()
                tbl = (row.get("table_name") or "").strip()
                col = (row.get("column_name") or "").strip()
                if not db or not tbl:
                    continue
                if col:
                    db_col_idxs[db].append(col_idx)
                    col_idx += 1
        assert col_idx == len(c_emb), f"Column count mismatch on {name}: {col_idx} vs {len(c_emb)}"

        la_by_q = {r["question"]: r for r in la_rows}
        sims = q_emb @ t_emb.T

        golds: List[Set[str]] = []
        preds_top1, hits_top1 = [], []
        preds_colmax, hits_colmax = [], []
        preds_la, hits_la = [], []
        preds_gert, hits_gert = [], []

        for i, item in enumerate(rows):
            gt = get_gold_set(item)
            if len(gt) < 2:
                continue
            golds.append(gt)
            raw_gs = item.get("gold_schema", item.get("schema_link", item.get("schema_routing", [])))
            raw_first = next(iter(raw_gs.keys() if isinstance(raw_gs, dict) else raw_gs))
            gold_db = get_db(raw_first)

            top20_idx = np.argsort(sims[i])[::-1][:20]
            seeds = [table_order[j] for j in top20_idx]
            z_db = compute_db_prior_z(seeds, q_emb[i], c_emb, db_col_idxs)

            db_top1 = get_db(seeds[0])
            hits_top1.append(int(db_top1 == gold_db))
            preds_top1.append(within_db_ppr(db_top1, sims[i], table_order, adj))

            z_db_lower = {k.lower(): v for k, v in z_db.items()}
            cand_dbs = sorted({get_db(s) for s in seeds})
            best_col_db = max(cand_dbs, key=lambda d: z_db_lower.get(d, -1e9))
            hits_colmax.append(int(best_col_db == gold_db))
            preds_colmax.append(within_db_ppr(best_col_db, sims[i], table_order, adj))

            la_item = la_by_q.get(item["question"], la_rows[i] if i < len(la_rows) else {})
            db_la = extract_linkalign_db(la_item)
            hits_la.append(int(db_la == gold_db))
            preds_la.append(within_db_ppr(db_la, sims[i], table_order, adj))

            gert_pred = run_gert_variant(seeds, adj, z_db, lam=0.8, decay=0.20, beta=0.85, use_conn=True)
            gert_top1_db = get_db(gert_pred[0]) if gert_pred else ""
            hits_gert.append(int(gert_top1_db == gold_db))
            preds_gert.append(gert_pred)

        res = {
            "Top1-Seed DB + PPR": eval_preds(golds, preds_top1, hits_top1),
            "ColMax-DB + PPR": eval_preds(golds, preds_colmax, hits_colmax),
            "LinkAlign-DB + PPR": eval_preds(golds, preds_la, hits_la),
            "GERT (Global Soft Pool)": eval_preds(golds, preds_gert, hits_gert),
        }
        all_results[name] = res
        print(f"\n=== {name} (N={len(golds)}) ===")
        for m, v in res.items():
            print(f"  {m:25s} | DB-Acc={v['db_acc']:6.2f}% | Rec={v['recall']:6.2f}% | CR={v['cr']:6.2f}% | Prec={v['precision']:5.2f}% | F1={v['f1']:5.2f}%")

    (out_dir / "cascade_ppr_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'cascade_ppr_results.json'}")


if __name__ == "__main__":
    main()
