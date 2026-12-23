#!/usr/bin/env python3
"""Prepare downstream Zero-Shot Text-to-SQL prompts from retrieval predictions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
RESULTS_ROOT = REPO_ROOT / "experiments" / "01_main_benchmark" / "results"
TEMPLATE_PATH = ROOT / "prompts" / "zero_shot_sql.txt"

_env_file = ROOT / ".env"
if _env_file.is_file():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

METHOD_DIRS = {
    "cred_sql": "CRED-SQL",
    "crush4sql": "CRUSH4SQL",
    "murre": "MURRE",
    "ppr_sql": "PPR-SQL",
    "hipporag2": "HippoRAG2",
    "rear": "REaR",
    "linkalign": "LinkAlign",
    "core_t": "CORE-T",
    "gert": "GERT",
}

DATASET_CFG = {
    "birdunion": {
        "name": "BirdUnion",
        "out_dir": ROOT / "data" / "prepared_prompts_birdunion",
        "db_root": Path(os.environ.get("BIRD_DB_ROOT", str(ROOT / "data" / "dev_database"))),
        "with_descriptions": True,
    },
    "synlink": {
        "name": "SynLink",
        "out_dir": ROOT / "data" / "prepared_prompts_synlink",
        "db_root": Path(os.environ.get("SYNLINK_DB_ROOT", str(ROOT / "data" / "synlink_dev_database"))),
        "with_descriptions": False,
    },
}


def extract_gold(row: dict) -> List[str]:
    g = row.get("schema_link", row.get("schema_routing", row.get("gold_schema", [])))
    if isinstance(g, dict):
        return list(g.keys())
    return list(g)


def extract_preds(row: dict, top_k: int = 15) -> List[str]:
    for key in ("pred_schema_link", "pred_schema", "retrieved_tables", "predicted_tables"):
        val = row.get(key)
        if isinstance(val, list):
            return val[:top_k]
    return []


def load_best_predictions(method_dir: Path, ds_name: str) -> List[dict]:
    """Load the deterministic prediction file or the highest-CR run among multi-run files."""
    candidates = sorted(method_dir.glob(f"*_{ds_name}*.json"))
    if not candidates:
        raise FileNotFoundError(f"No prediction files for {ds_name} in {method_dir}")
    if len(candidates) == 1:
        return json.loads(candidates[0].read_text(encoding="utf-8"))

    best_rows: Optional[List[dict]] = None
    best_cr = -1.0
    for path in candidates:
        rows = json.loads(path.read_text(encoding="utf-8"))
        hits = sum(
            {t.strip().lower() for t in extract_gold(r)}.issubset(
                {t.strip().lower() for t in extract_preds(r)}
            )
            for r in rows
        )
        cr = hits / max(len(rows), 1)
        if cr > best_cr:
            best_cr = cr
            best_rows = rows
    assert best_rows is not None
    return best_rows


def load_ddl_map(db_root: Path) -> Dict[str, str]:
    """Load per-table CREATE TABLE blocks from SQLite databases."""
    ddl_map: Dict[str, str] = {}
    for db_dir in sorted(db_root.iterdir()):
        if not db_dir.is_dir():
            continue
        db_id = db_dir.name
        sqlite_path = db_dir / f"{db_id}.sqlite"
        if not sqlite_path.is_file():
            continue
        conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
            ).fetchall()
        finally:
            conn.close()
        for tname, tsql in rows:
            if tname.lower().startswith("sqlite_"):
                continue
            key = f"{db_id}.{tname}".lower()
            ddl_map[key] = (
                f"Candidate table: {db_id}.{tname}\n"
                f"Executable SQLite table name: {tname}\n"
                f"{tsql.strip().rstrip(';')};"
            )
    return ddl_map


def load_column_descriptions(db_root: Path) -> Dict[str, str]:
    """Load official BIRD database_description column annotations."""
    desc_map: Dict[str, str] = {}
    for db_dir in sorted(db_root.iterdir()):
        dd_dir = db_dir / "database_description"
        if not dd_dir.is_dir():
            continue
        db_id = db_dir.name
        for csv_path in sorted(dd_dir.glob("*.csv")):
            key = f"{db_id}.{csv_path.stem}".lower()
            lines = []
            try:
                raw_text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
                for row in csv.DictReader(raw_text.splitlines()):
                    orig = (row.get("original_column_name") or "").strip()
                    cname = (row.get("column_name") or "").strip()
                    cdesc = (row.get("column_description") or "").strip()
                    vdesc = (row.get("value_description") or "").strip()
                    if not orig:
                        continue
                    parts = []
                    if cname and cname.lower() != orig.lower():
                        parts.append(cname)
                    if cdesc and cdesc.lower() not in (orig.lower(), cname.lower()):
                        parts.append(cdesc)
                    if vdesc and vdesc.lower() != "not useful":
                        vclean = " ".join(vdesc.split())
                        if len(vclean) > 120:
                            vclean = vclean[:117] + "..."
                        parts.append(f"values: {vclean}")
                    if parts:
                        line = "; ".join(parts)
                        if len(line) > 180:
                            line = line[:177] + "..."
                        lines.append(f"-- {orig}: {line}")
            except Exception:
                continue
            if lines:
                desc_map[key] = "\n".join(lines)
    return desc_map


def build_schema_text(
    cands: List[str],
    ddl_map: Dict[str, str],
    desc_map: Dict[str, str],
) -> str:
    blocks = []
    for t in cands:
        key = t.strip().lower()
        blk = ddl_map.get(key)
        if blk is None:
            continue
        desc = desc_map.get(key)
        if desc:
            blk = f"{blk}\n-- Column descriptions:\n{desc}"
        blocks.append(blk)
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare downstream Text-to-SQL prompts.")
    parser.add_argument("--dataset", choices=list(DATASET_CFG.keys()), required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help="Method keys to prepare (or 'all').",
    )
    parser.add_argument("--min-tables", type=int, default=3, help="Minimum gold tables per query.")
    parser.add_argument("--top-k", type=int, default=15, help="Candidate table budget.")
    args = parser.parse_args()

    cfg = DATASET_CFG[args.dataset]
    ds_name = cfg["name"]
    out_dir: Path = cfg["out_dir"]
    db_root: Path = cfg["db_root"]
    out_dir.mkdir(parents=True, exist_ok=True)

    template = TEMPLATE_PATH.read_text(encoding="utf-8").rstrip() + "\n"
    ddl_map = load_ddl_map(db_root)
    desc_map = load_column_descriptions(db_root) if cfg["with_descriptions"] else {}

    methods = list(METHOD_DIRS.keys()) if "all" in args.methods else args.methods
    ref_rows = load_best_predictions(RESULTS_ROOT / "GERT", ds_name)
    selected = [i for i, r in enumerate(ref_rows) if len(set(extract_gold(r))) >= args.min_tables]

    for cond in methods:
        pred_rows = load_best_predictions(RESULTS_ROOT / METHOD_DIRS[cond], ds_name)
        by_q = {r.get("question", ""): r for r in pred_rows}
        out_rows = []
        cr_hits = 0

        for idx in selected:
            ref = ref_rows[idx]
            pred_row = pred_rows[idx] if idx < len(pred_rows) and pred_rows[idx].get("question") == ref.get("question") else by_q.get(ref.get("question", ""), ref)
            gold_schema = extract_gold(ref)
            cands = extract_preds(pred_row, top_k=args.top_k)
            schema_text = build_schema_text(cands, ddl_map, desc_map)
            prompt = template.replace("{SCHEMA}", schema_text).replace("{QUESTION}", ref["question"])

            if {t.strip().lower() for t in gold_schema}.issubset({t.strip().lower() for t in cands}):
                cr_hits += 1

            out_rows.append(
                {
                    "question_id": ref.get("question_id", idx),
                    "db_id": ref["db_id"],
                    "question": ref["question"],
                    "gold_sql": ref.get("SQL", ref.get("sql", "")),
                    "gold_schema": gold_schema,
                    "condition": cond,
                    "candidate_tables": cands,
                    "candidate_count": len(cands),
                    "schema_text": schema_text,
                    "prompt": prompt,
                }
            )

        out_path = out_dir / f"{cond}.json"
        out_path.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{ds_name}:{cond}] N={len(out_rows)} | CR@{args.top_k}={cr_hits/max(len(out_rows),1)*100:.2f}%")


if __name__ == "__main__":
    main()
