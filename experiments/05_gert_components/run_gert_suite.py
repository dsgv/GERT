#!/usr/bin/env python3
"""Run the GERT retrieval pipeline and component ablation experiments."""

from __future__ import annotations

import csv
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from db_disambiguation import (
    get_db,
    load_fk_graph,
    personalized_pagerank_fast,
    strict_name,
)
from connectivity_selection import (
    BENCHMARKS,
    check_connectivity_metrics,
    select_connected_topk,
)

PPR_CACHE_ROOT = Path(os.getenv("PPR_CACHE_ROOT", str(REPO_ROOT / "experiments/05_gert_components/live_cache")))
GERT_RESULT_DIR = REPO_ROOT / "experiments/01_main_benchmark/results/GERT"
GERT_BACKUP_DIR = REPO_ROOT / "experiments/01_main_benchmark/results/GERT_v1_backup"
DRAW_DIR = REPO_ROOT / "Draw"
DOWNSTREAM_ROOT = REPO_ROOT / "experiments/03_downstream_text2sql"
PROMPTS_DIR = DOWNSTREAM_ROOT / "data/prepared_prompts"
RESULTS_OUT = HERE / "results/final_gert_summary.json"

ORIG_TIME_SEC = {
    "SpiderUnion": 0.1453,
    "BirdUnion": 0.1407,
    "SynLink": 0.2514,
}


def load_db_column_indices(schema_csv: Path) -> Dict[str, List[int]]:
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
    return dict(db_col_idxs)


def compute_db_prior_z(
    seeds: List[str],
    q_vec: np.ndarray,
    c_emb: np.ndarray,
    db_col_idxs: Dict[str, List[int]],
) -> Dict[str, float]:
    cand_dbs = sorted({get_db(s) for s in seeds})
    vals = []
    for d in cand_dbs:
        idxs = db_col_idxs.get(d, [])
        if idxs:
            vals.append(float(np.max(c_emb[idxs] @ q_vec)))
        else:
            vals.append(0.0)
    mu_v = mean(vals) if vals else 0.0
    var_v = mean([(x - mu_v) ** 2 for x in vals]) if vals else 1.0
    std_v = math.sqrt(var_v) if var_v > 1e-8 else 1.0
    return {d: (v - mu_v) / std_v for d, v in zip(cand_dbs, vals)}


def run_gert_variant(
    seeds: List[str],
    adj: Dict[str, List[str]],
    z_db: Dict[str, float],
    *,
    lam: float = 0.8,
    alpha: float = 0.85,
    decay: float = 0.3,
    beta: float = 0.7,
    use_conn: bool = True,
    top_k: int = 15,
) -> List[str]:
    if beta == 0.0:
        # Pure dense semantic retrieval (w/o Graph Propagation)
        return seeds[:top_k]

    pers = {}
    for i, s in enumerate(seeds):
        w = math.exp(-decay * i) if decay > 0.0 else 1.0
        if lam != 0.0:
            w *= math.exp(lam * z_db.get(get_db(s), 0.0))
        pers[s] = w
    z = sum(pers.values())
    if z > 0:
        pers = {k: v / z for k, v in pers.items()}

    ppr_s = personalized_pagerank_fast(seeds, adj, pers, alpha=alpha)
    zp = sum(ppr_s.values())
    if zp > 0:
        ppr_s = {k: v / zp for k, v in ppr_s.items()}

    ret_s = {s: 1.0 / (i + 1) for i, s in enumerate(seeds)}
    zr = sum(ret_s.values())
    if zr > 0:
        ret_s = {k: v / zr for k, v in ret_s.items()}

    all_n = set(ppr_s.keys()) | set(ret_s.keys())
    fused = {n: (1.0 - beta) * ret_s.get(n, 0.0) + beta * ppr_s.get(n, 0.0) for n in all_n}

    if use_conn:
        return select_connected_topk(fused, adj, top_k=top_k, mode="reachable")
    return [n for n, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]]


def evaluate_predictions(
    rows: List[dict],
    preds: List[List[str]],
    adj: Dict[str, List[str]],
) -> dict:
    recs, precs, crs, f1s = [], [], [], []
    by_cnt: Dict[int, List[float]] = defaultdict(list)
    gold_conn_mt, reach_conn_all = [], []

    for r, p in zip(rows, preds):
        top15 = p[:15]
        gs = {strict_name(x) for x in r["gold_schema"]}
        ps = {strict_name(x) for x in top15}
        h = len(gs & ps)
        rec = h / len(gs)
        prec = h / len(ps) if ps else 0.0
        cr = float(gs <= ps)
        f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
        recs.append(rec)
        precs.append(prec)
        crs.append(cr)
        f1s.append(f1)
        by_cnt[min(len(gs), 4)].append(cr)

        gc, rc, _ = check_connectivity_metrics(top15, r["gold_schema"], adj)
        if len(gs) >= 2:
            gold_conn_mt.append(float(gc))
        reach_conn_all.append(float(rc))

    return {
        "recall": round(mean(recs) * 100, 2),
        "cr": round(mean(crs) * 100, 2),
        "precision": round(mean(precs) * 100, 2),
        "f1": round(mean(f1s) * 100, 2),
        "cr15_by_count": [round(mean(by_cnt[k]), 4) for k in [1, 2, 3, 4]],
        "multi_table_gold_conn": round(mean(gold_conn_mt) * 100, 2),
        "output_fk_reachable_conn": round(mean(reach_conn_all) * 100, 2),
    }


def collect_bird_ddl_map() -> Dict[str, str]:
    ddl_map: Dict[str, str] = {}
    for name in (
        "core_t.json",
        "cred_sql.json",
        "crush4sql.json",
        "dense.json",
        "gert.json",
        "linkalign.json",
        "murre.json",
        "ppr_sql.json",
    ):
        p = PROMPTS_DIR / name
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        for r in rows:
            parts = r["schema_text"].split("\n\nCandidate table: ")
            for idx, blk in enumerate(parts):
                full_blk = blk if idx == 0 else ("Candidate table: " + blk)
                first = full_blk.splitlines()[0]
                if first.startswith("Candidate table: "):
                    key = first.split("Candidate table: ", 1)[1].strip().lower()
                    ddl_map[key] = full_blk.strip()

    # Also harvest any remaining BirdUnion tables from full.json (first query contains all tables)
    full_path = PROMPTS_DIR / "full.json"
    if full_path.exists():
        full_rows = json.loads(full_path.read_text(encoding="utf-8"))
        if full_rows:
            parts = full_rows[0]["schema_text"].split("\n\nCandidate table: ")
            for idx, blk in enumerate(parts):
                full_blk = blk if idx == 0 else ("Candidate table: " + blk)
                first = full_blk.splitlines()[0]
                if first.startswith("Candidate table: "):
                    key = first.split("Candidate table: ", 1)[1].strip().lower()
                    if key not in ddl_map:
                        ddl_map[key] = full_blk.strip()

    # Fallback for works_cycles.businessentity
    wc_db = DOWNSTREAM_ROOT / "data/dev_database/works_cycles/works_cycles.sqlite"
    if "works_cycles.businessentity" not in ddl_map and wc_db.exists():
        conn = sqlite3.connect(str(wc_db))
        row = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND lower(name)='businessentity'"
        ).fetchone()
        conn.close()
        if row:
            tname, tsql = row
            ddl_map["works_cycles.businessentity"] = (
                f"Candidate table: works_cycles.{tname}\n"
                f"Executable SQLite table name: {tname}\n"
                f"{tsql.rstrip(';')};"
            )
    # Known BIRD schema CSV -> SQLite table name aliases
    aliases = {
        "student_loan.filed_for_bankruptcy": "student_loan.filed_for_bankrupcy",
        "card_games.ruling": "card_games.rulings",
    }
    for src, dst in aliases.items():
        if src not in ddl_map and dst in ddl_map:
            ddl_map[src] = ddl_map[dst]
    return ddl_map


def update_downstream_gert_prompt(bird_preds: List[List[str]], bird_orig_rows: List[dict]) -> dict:
    template = (DOWNSTREAM_ROOT / "prompts/zero_shot_sql.txt").read_text(encoding="utf-8").rstrip() + "\n"
    ddl_map = collect_bird_ddl_map()

    gert_prompt_path = PROMPTS_DIR / "gert.json"
    backup_path = DOWNSTREAM_ROOT / "data/gert_prompt_v1_backup.json"
    if not backup_path.exists():
        shutil.copy2(gert_prompt_path, backup_path)

    ref_rows = json.loads(backup_path.read_text(encoding="utf-8"))
    pred_by_qid = {r["question_id"]: p for r, p in zip(bird_orig_rows, bird_preds)}

    out_rows = []
    missing_keys = []
    gold_complete = 0

    for ref in ref_rows:
        qid = ref["question_id"]
        cands = pred_by_qid[qid][:15]
        blocks = []
        for t in cands:
            blk = ddl_map.get(t.lower())
            if blk is None:
                missing_keys.append(t)
            else:
                blocks.append(blk)

        schema_text = "\n\n".join(blocks)
        prompt = template.replace("{SCHEMA}", schema_text).replace("{QUESTION}", ref["question"])

        gset = {x.lower() for x in ref["gold_schema"]}
        pset = {x.lower() for x in cands}
        if gset <= pset:
            gold_complete += 1

        out_rows.append(
            {
                "question_id": qid,
                "db_id": ref["db_id"],
                "question": ref["question"],
                "gold_sql": ref["gold_sql"],
                "gold_schema": ref["gold_schema"],
                "condition": "gert",
                "candidate_tables": cands,
                "candidate_count": len(cands),
                "schema_text": schema_text,
                "prompt": prompt,
            }
        )

    gert_prompt_path.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "path": str(gert_prompt_path),
        "num_queries": len(out_rows),
        "missing_ddls": len(missing_keys),
        "missing_examples": missing_keys[:5],
        "cr15_100": gold_complete,
    }


def main() -> None:
    GERT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)

    summary = {"main": {}, "ablation": {}, "timing": {}, "downstream_prompt": {}}
    bird_final_preds = None
    bird_orig_rows = None

    for key in ["spider", "bird", "synlink"]:
        cfg = BENCHMARKS[key]
        ds_name = cfg["name"]
        adj, _, _ = load_fk_graph(cfg["schema_csv"])
        rows = json.loads(cfg["seeds_json"].read_text(encoding="utf-8"))
        db_col_idxs = load_db_column_indices(cfg["schema_csv"])
        c_emb = np.load(PPR_CACHE_ROOT / key / "column_embeddings.npz")["embeddings"]
        q_emb = np.load(PPR_CACHE_ROOT / key / f"query_embeddings_{len(rows)}.npz")["embeddings"]

        # 1) Measure DB-Prior overhead
        t0 = time.perf_counter()
        z_db_list = [
            compute_db_prior_z(r["pred_schema"][:20], q_emb[i], c_emb, db_col_idxs)
            for i, r in enumerate(rows)
        ]
        db_prior_ms = (time.perf_counter() - t0) / len(rows) * 1000.0

        # 2) Run Full New GERT & measure connectivity selection overhead vs plain truncation
        t_full_start = time.perf_counter()
        full_preds = [
            run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.8, decay=0.3, beta=0.7, use_conn=True)
            for r, z_db in zip(rows, z_db_list)
        ]
        t_full_ms = (time.perf_counter() - t_full_start) / len(rows) * 1000.0

        t_noconn_start = time.perf_counter()
        noconn_preds = [
            run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.8, decay=0.3, beta=0.7, use_conn=False)
            for r, z_db in zip(rows, z_db_list)
        ]
        t_noconn_ms = (time.perf_counter() - t_noconn_start) / len(rows) * 1000.0
        conn_overhead_ms = max(0.0, t_full_ms - t_noconn_ms)
        total_overhead_ms = db_prior_ms + conn_overhead_ms
        new_total_sec = round(ORIG_TIME_SEC[ds_name] + total_overhead_ms / 1000.0, 4)

        summary["timing"][ds_name] = {
            "orig_gert_sec": ORIG_TIME_SEC[ds_name],
            "db_prior_ms": round(db_prior_ms, 3),
            "conn_select_ms": round(conn_overhead_ms, 3),
            "total_added_ms": round(total_overhead_ms, 3),
            "new_gert_sec": new_total_sec,
        }

        # 3) Save updated main benchmark prediction JSON (backing up original first)
        gert_json_path = GERT_RESULT_DIR / f"GERT_{ds_name}.json"
        backup_json_path = GERT_BACKUP_DIR / f"GERT_{ds_name}.json"
        if not backup_json_path.exists():
            shutil.copy2(gert_json_path, backup_json_path)

        orig_rows = json.loads(backup_json_path.read_text(encoding="utf-8"))
        assert len(orig_rows) == len(full_preds), f"Length mismatch on {ds_name}"
        for item, pred in zip(orig_rows, full_preds):
            item["pred_schema_link"] = pred
        gert_json_path.write_text(json.dumps(orig_rows, indent=2, ensure_ascii=False), encoding="utf-8")

        if key == "bird":
            bird_final_preds = full_preds
            bird_orig_rows = orig_rows

        # 4) Evaluate Main + Full Ablation Suite
        ablation_configs = [
            ("GERT (Full)", full_preds),
            (
                "w/o DB-Context Prior",
                [
                    run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.0, decay=0.3, beta=0.7, use_conn=True)
                    for r, z_db in zip(rows, z_db_list)
                ],
            ),
            ("w/o Connectivity Guarantee", noconn_preds),
            (
                "w/o Graph Propagation",
                [
                    run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.8, decay=0.3, beta=0.0, use_conn=False)
                    for r, z_db in zip(rows, z_db_list)
                ],
            ),
            (
                "w/o Semantic Score",
                [
                    run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.8, decay=0.3, beta=1.0, use_conn=True)
                    for r, z_db in zip(rows, z_db_list)
                ],
            ),
            (
                "w/o Seed Decay",
                [
                    run_gert_variant(r["pred_schema"][:20], adj, z_db, lam=0.8, decay=0.0, beta=0.7, use_conn=True)
                    for r, z_db in zip(rows, z_db_list)
                ],
            ),
        ]

        summary["ablation"][ds_name] = {}
        print(f"\n================ {ds_name} (N={len(rows)}) ================")
        print(
            f"Timing: orig={ORIG_TIME_SEC[ds_name]:.4f}s + db_prior={db_prior_ms:.3f}ms "
            f"+ conn={conn_overhead_ms:.3f}ms => new={new_total_sec:.4f}s/query"
        )
        for name, preds in ablation_configs:
            m = evaluate_predictions(rows, preds, adj)
            summary["ablation"][ds_name][name] = m
            if name == "GERT (Full)":
                summary["main"][ds_name] = m
            print(
                f"  {name:<26} | Rec={m['recall']:5.2f}  CR={m['cr']:5.2f}  "
                f"Prec={m['precision']:5.2f}  F1={m['f1']:5.2f} | "
                f"GoldConn={m['multi_table_gold_conn']:5.2f}  OutConn={m['output_fk_reachable_conn']:6.2f} | "
                f"byCnt={m['cr15_by_count']}"
            )

    # 5) Update Downstream Text-to-SQL prepared_prompts/gert.json
    ds_info = update_downstream_gert_prompt(bird_final_preds, bird_orig_rows)
    summary["downstream_prompt"] = ds_info
    print(f"\n=== Downstream Prompt Updated ===")
    print(json.dumps(ds_info, indent=2, ensure_ascii=False))

    # 6) Update Draw/02_table_count.json and Draw/03_query_time_comparison.json
    tc_path = DRAW_DIR / "02_table_count.json"
    tc_data = json.loads(tc_path.read_text(encoding="utf-8"))
    for ds_name in ["SpiderUnion", "BirdUnion", "SynLink"]:
        tc_data["datasets"][ds_name]["cr15"]["GERT"] = summary["main"][ds_name]["cr15_by_count"]
    tc_path.write_text(json.dumps(tc_data, indent=2, ensure_ascii=False), encoding="utf-8")

    tm_path = DRAW_DIR / "03_query_time_comparison.json"
    tm_data = json.loads(tm_path.read_text(encoding="utf-8"))
    for ds_name in ["SpiderUnion", "BirdUnion", "SynLink"]:
        tm_data["time_seconds"][ds_name]["GERT"] = summary["timing"][ds_name]["new_gert_sec"]
    tm_path.write_text(json.dumps(tm_data, indent=2, ensure_ascii=False), encoding="utf-8")

    RESULTS_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full summary to {RESULTS_OUT}")
    print(f"Updated {tc_path} and {tm_path}")


if __name__ == "__main__":
    main()
