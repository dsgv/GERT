#!/usr/bin/env python3
"""Aggregate three DeepSeek-V3.2 rounds for downstream Text-to-SQL results.

Reads per-query results from the archived run directories, applies Top-15
restricted evaluation and the empty-result rule for EX, and prints mean +/-
sample standard deviation across three rounds.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_env_file = ROOT / ".env"
if _env_file.is_file():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

E2E = ROOT / "runs_and_results" / "e2e_generation"
MAC = ROOT / "runs_and_results" / "macsql_runs"
BIRD_DB_ROOT = Path(os.environ.get("BIRD_DB_ROOT", str(ROOT / "data" / "dev_database")))
SYN_DB_ROOT = Path(os.environ.get("SYNLINK_DB_ROOT", str(ROOT / "data" / "synlink_dev_database")))

BIRD_DIR = E2E / "birdunion"
SYN_DIR = E2E / "synlink"

BIRD_PREP = ROOT / "data" / "prepared_prompts_birdunion"
SYN_PREP = ROOT / "data" / "prepared_prompts_synlink"

CONDITIONS = [
    ("full", "Full Schema"),
    ("cred_sql", "CRED-SQL"),
    ("crush4sql", "CRUSH4SQL"),
    ("murre", "MURRE"),
    ("ppr_sql", "PPR-SQL"),
    ("hipporag2", "HippoRAG 2"),
    ("linkalign", "LinkAlign"),
    ("core_t", "CORE-T"),
    ("gert", "GERT"),
]
SYN_CONDITIONS = [item for item in CONDITIONS if item[0] != "full"]

BIRD_CTX = {
    "full": None,
    "cred_sql": 96.95,
    "crush4sql": 97.19,
    "murre": 97.60,
    "ppr_sql": 94.82,
    "hipporag2": 96.11,
    "linkalign": 96.79,
    "core_t": 96.76,
    "gert": 96.87,
}
SYN_CTX = {
    "cred_sql": 99.46,
    "crush4sql": 99.43,
    "murre": 99.43,
    "ppr_sql": 99.38,
    "hipporag2": 99.42,
    "linkalign": 99.44,
    "core_t": 99.45,
    "gert": 99.43,
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def gold_map(prep_dir: Path, condition: str) -> dict[int, set[str]]:
    rows = load_json(prep_dir / f"{condition}.json")
    result = {}
    for row in rows:
        gold = set()
        for table in row["gold_schema"]:
            gold.add(table.split(".")[-1].casefold())
        result[int(row["question_id"])] = gold
    return result


def table_cr(prep_dir: Path, condition: str) -> float:
    if condition == "full":
        return 100.0
    rows = load_json(prep_dir / f"{condition}.json")
    covered = 0
    for row in rows:
        gold = {t.casefold() for t in row["gold_schema"]}
        cand = {t.casefold() for t in row["candidate_tables"]}
        covered += int(gold <= cand)
    return covered / len(rows) * 100.0


def strict_correct(row: dict, gold_tables: set[str]) -> bool:
    if not row.get("execution_correct"):
        return False
    if row.get("gold_result_rows") == 0 and row.get("predicted_result_rows") == 0:
        sql = (row.get("predicted_sql") or "").casefold()
        identifiers = set(re.findall(r"[a-z_][a-z0-9_]*", sql))
        return gold_tables <= identifiers
    return True


def referenced_tables(db_path: Path, sql: str) -> set[str]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    tables: set[str] = set()

    def authorizer(action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_READ:
            tables.add(str(arg1).casefold())
        return sqlite3.SQLITE_OK

    connection.set_authorizer(authorizer)
    deadline = time.perf_counter() + 5.0
    connection.set_progress_handler(
        lambda: 1 if time.perf_counter() > deadline else 0, 10000
    )
    try:
        connection.execute(sql).fetchmany(1)
    except Exception:
        pass
    connection.close()
    return tables


def prepared_map(prep_dir: Path, condition: str) -> dict[int, dict]:
    return {
        int(row["question_id"]): row
        for row in load_json(prep_dir / f"{condition}.json")
    }


def load_condition_rows(path: Path) -> list[dict]:
    return load_json(path)


def condition_metric(
    run_dir: Path,
    condition: str,
    strict: bool,
    prep_dir: Path,
    expected_n: int,
    db_root: Path,
) -> dict:
    per_query = load_condition_rows(run_dir / "per_query.json")
    rows = [row for row in per_query if row.get("condition") == condition]
    if not rows:
        return None
    if len(rows) != expected_n:
        raise ValueError(
            f"{run_dir / 'per_query.json'} {condition}: expected {expected_n}, got {len(rows)}"
        )
    prep = prepared_map(prep_dir, condition)
    correct = 0
    for row in rows:
        qid = int(row["question_id"])
        prepared = prep[qid]
        gold = {t.split(".")[-1].casefold() for t in prepared["gold_schema"]}
        base = (
            strict_correct(row, gold)
            if strict
            else bool(row.get("execution_correct"))
        )
        if not base:
            continue
        allowed = {t.casefold() for t in prepared["candidate_tables"]}
        db_path = db_root / row["db_id"] / f"{row['db_id']}.sqlite"
        actual = referenced_tables(db_path, row.get("predicted_sql") or "")
        qualified = {f"{row['db_id'].casefold()}.{table}" for table in actual}
        if qualified <= allowed:
            correct += 1
    tokens = statistics.mean(float(row["total_tokens"]) for row in rows)
    return {
        "n": len(rows),
        "execution_accuracy": correct / len(rows) * 100.0,
        "avg_total_tokens": tokens,
    }


def run_dir_for(base: Path, condition: str, run: int) -> Path:
    return base / f"run{run}" / "results"


def stats(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def summarize(
    base: Path, prep_dir: Path, conditions: list, expected_n: int, strict: bool
):
    db_root = BIRD_DB_ROOT if base == BIRD_DIR else SYN_DB_ROOT
    out = []
    for condition, label in conditions:
        cr = table_cr(prep_dir, condition)
        ex_values = []
        token_values = []
        rounds = []
        for run in (1, 2, 3):
            result_dir = run_dir_for(base, condition, run)
            if not (result_dir / "per_query.json").is_file():
                continue
            metric = condition_metric(
                result_dir, condition, strict, prep_dir, expected_n, db_root
            )
            if metric is None:
                continue
            ex_values.append(metric["execution_accuracy"])
            token_values.append(metric["avg_total_tokens"])
            rounds.append(run)
        if not ex_values:
            raise ValueError(f"No completed rounds found for {condition} in {base}")
        ex_mean, ex_std = stats(ex_values)
        tok_mean, tok_std = stats(token_values)
        ctx_map = BIRD_CTX if base == BIRD_DIR else SYN_CTX
        out.append(
            {
                "condition": condition,
                "label": label,
                "table_cr": cr,
                "rounds": rounds,
                "round_count": len(rounds),
                "ex_values": ex_values,
                "ex_mean": ex_mean,
                "ex_std": ex_std,
                "tokens_values": token_values,
                "tokens_mean": tok_mean,
                "tokens_std": tok_std,
                "ctx": ctx_map.get(condition),
            }
        )
    return out


def load_mac_metrics(result_dir: Path) -> dict:
    return load_json(result_dir / "metrics.json")["metrics"]


def summarize_mac():
    dirs = [
        MAC / "birdunion_run1" / "results",
        MAC / "birdunion_run2" / "results",
        MAC / "birdunion_run3" / "results",
    ]
    out = []
    for condition, label in [
        ("mac_selector", "MAC-SQL (Native Selector)"),
        ("gert_selector", "MAC-SQL + GERT"),
    ]:
        ex_values = []
        token_values = []
        ctx_values = []
        for directory in dirs:
            metric = load_mac_metrics(directory)[condition]
            ex_values.append(metric["execution_accuracy"] * 100.0)
            token_values.append(metric["avg_pipeline_tokens"])
            ctx_values.append(metric["context_reduction"] * 100.0)
        ex_mean, ex_std = stats(ex_values)
        tok_mean, tok_std = stats(token_values)
        out.append(
            {
                "condition": condition,
                "label": label,
                "ex_values": ex_values,
                "ex_mean": ex_mean,
                "ex_std": ex_std,
                "tokens_values": token_values,
                "tokens_mean": tok_mean,
                "tokens_std": tok_std,
                "ctx": statistics.mean(ctx_values),
            }
        )
    return out


def main():
    bird = summarize(BIRD_DIR, BIRD_PREP, CONDITIONS, 227, strict=False)
    syn = summarize(SYN_DIR, SYN_PREP, SYN_CONDITIONS, 728, strict=True)
    mac_dirs = [
        MAC / "birdunion_run1" / "results",
        MAC / "birdunion_run2" / "results",
        MAC / "birdunion_run3" / "results",
    ]
    mac = summarize_mac() if all(d.is_dir() for d in mac_dirs) else None

    def fmt_ex(entry):
        return f"{entry['ex_mean']:.2f} ± {entry['ex_std']:.2f}"

    def fmt_tok(entry):
        return f"{entry['tokens_mean']:,.1f} ± {entry['tokens_std']:,.1f}"

    print("## BirdUnion 227 (DeepSeek-V3.2, 3 rounds)\n")
    print("| Method | Table CR@15 | EX | CtxRed | Tokens | EX values |")
    print("|---|---:|---:|---:|---:|---|")
    for entry in bird:
        ctx = "--" if entry["ctx"] is None else f"{entry['ctx']:.2f}"
        vals = ", ".join(f"{v:.2f}" for v in entry["ex_values"])
        rounds_note = "" if entry["round_count"] == 3 else f" ({entry['round_count']} rounds)"
        print(
            f"| {entry['label']}{rounds_note} | {entry['table_cr']:.2f} | {fmt_ex(entry)} | {ctx} | "
            f"{fmt_tok(entry)} | {vals} |"
        )

    print("\n## SynLink 728 (DeepSeek-V3.2, 3 rounds, Strict EX)\n")
    print("| Method | Table CR@15 | Strict EX | CtxRed | Tokens | Strict EX values |")
    print("|---|---:|---:|---:|---:|---|")
    for entry in syn:
        ctx = "--" if entry["ctx"] is None else f"{entry['ctx']:.2f}"
        vals = ", ".join(f"{v:.2f}" for v in entry["ex_values"])
        print(
            f"| {entry['label']} | {entry['table_cr']:.2f} | {fmt_ex(entry)} | {ctx} | "
            f"{fmt_tok(entry)} | {vals} |"
        )

    if mac is None:
        print("\n## MAC-SQL BirdUnion 227: skipped (three-round results not available)")
    else:
        print("\n## MAC-SQL BirdUnion 227 (DeepSeek-V3.2, 3 rounds)\n")
        print("| Pipeline / Selector | EX | CtxRed | Tokens | EX values |")
        print("|---|---:|---:|---:|---|")
        for entry in mac:
            vals = ", ".join(f"{v:.2f}" for v in entry["ex_values"])
            print(
                f"| {entry['label']} | {fmt_ex(entry)} | {entry['ctx']:.2f} | "
                f"{fmt_tok(entry)} | {vals} |"
            )

    payload = {"birdunion_227": bird, "synlink_728": syn, "macsql_birdunion_227": mac}
    output = ROOT / "runs_and_results" / "three_round_summary.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON summary written to {output}")


if __name__ == "__main__":
    main()
