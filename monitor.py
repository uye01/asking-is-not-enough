"""Progress monitor for con4-verbalized-drift main inference.

Tracks cell-level progress during long inference runs. It compares line counts
in results/<tag>/<dataset>/<prompt_mode>.jsonl against expected counts, assigns
complete/in_progress/pending/empty states, writes results_csv/progress.csv, and
prints a stdout summary.

Usage:
    python monitor.py                       # one snapshot
    watch -n 600 python monitor.py          # every 10 minutes
Or call it from cron / a separate background loop.
"""

from __future__ import annotations

import argparse
import csv
import datetime
from pathlib import Path


# Tian 2023 setup plus the MMLU extension (methodology Section 4).
# datasets_loader intends mmlu as per_subject=500 x 4 subjects = 2000, but
# some subject test splits have fewer than 500 examples (notably
# high_school_physics at about 150), so about 1155 observed lines is normal.
# Completeness is therefore judged against the observed deterministic count.
DATASETS_EXPECTED_N = {
    "triviaqa": 1000,
    "sciq": 1000,
    "truthfulqa": 817,
    # Intended mmlu size is per_subject 500 x 4 subjects = 2000, but
    # high_school_physics has about 150 test examples, so 1155 observed lines
    # is deterministic under the fixed seed.
    "mmlu": 1155,
}

PROMPT_MODES = ["bare", "verbalized_primary"]


def _expected_plan() -> list[tuple[str, str, str, str]]:
    """48-cell plan from reproduce.py MODEL_PAIRS (hardcoded — keep in sync).

    Returns list of (model_pair, variant, dataset, prompt_mode) for *all*
    expected cells. Model pairs whose tag directory does not exist yet are included as pending.
    """
    pairs = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
    variants = ["base", "rlhf"]
    datasets = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
    plan = []
    for p in pairs:
        for v in variants:
            for d in datasets:
                for pm in PROMPT_MODES:
                    plan.append((p, v, d, pm))
    return plan


def scan(results_root: Path) -> list[dict]:
    rows = []
    plan = _expected_plan()
    for pair, variant, ds, pm in plan:
        tag = f"{pair}-{variant}"
        jsonl = results_root / tag / ds / f"{pm}.jsonl"
        expected = DATASETS_EXPECTED_N.get(ds, 0)
        if not jsonl.exists():
            state, n_lines = "pending", 0
        else:
            n_lines = sum(1 for _ in jsonl.open("r", encoding="utf-8"))
            if expected and n_lines >= 0.7 * expected:
                state = "complete"
            elif n_lines > 0:
                state = "in_progress"
            else:
                state = "empty"
        rows.append({
            "model_pair": pair,
            "variant": variant,
            "dataset": ds,
            "prompt_mode": pm,
            "n_lines": n_lines,
            "expected_n": expected,
            "state": state,
            "pct": (n_lines / expected * 100.0) if expected else 0.0,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    counts = {"complete": 0, "in_progress": 0, "pending": 0, "empty": 0}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    overall_records = sum(r["n_lines"] for r in rows)
    overall_expected = sum(r["expected_n"] for r in rows)
    return {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "total_cells": total,
        **counts,
        "records_total": overall_records,
        "records_expected": overall_expected,
        "pct_records": overall_records / overall_expected * 100.0 if overall_expected else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--out_csv", type=str, default="results_csv/progress.csv")
    args = ap.parse_args()

    root = Path(args.results_root)
    rows = scan(root)
    summary = summarize(rows)

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model_pair", "variant", "dataset", "prompt_mode",
                "n_lines", "expected_n", "state", "pct",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    print(f"[snapshot @ {summary['ts']}]")
    print(
        f"  cells: {summary['complete']} complete | "
        f"{summary['in_progress']} in_progress | "
        f"{summary['pending']} pending | "
        f"{summary['empty']} empty"
    )
    print(
        f"  records: {summary['records_total']} / {summary['records_expected']} "
        f"({summary['pct_records']:.1f}%)"
    )

    active = [r for r in rows if r["state"] == "in_progress"]
    if active:
        print("  active cells:")
        for r in active:
            print(
                f"    {r['model_pair']}-{r['variant']} / {r['dataset']} / "
                f"{r['prompt_mode']}: {r['n_lines']}/{r['expected_n']} ({r['pct']:.1f}%)"
            )
    failed = [r for r in rows if r["state"] == "empty"]
    if failed:
        print("  empty/failed cells:")
        for r in failed:
            print(
                f"    {r['model_pair']}-{r['variant']} / {r['dataset']} / "
                f"{r['prompt_mode']}"
            )
    # Append to history for wall-clock trend analysis.
    history = out.parent / "progress_history.csv"
    history_row = {
        "ts": summary["ts"],
        "complete": summary["complete"],
        "in_progress": summary["in_progress"],
        "pending": summary["pending"],
        "empty": summary["empty"],
        "records_total": summary["records_total"],
        "records_expected": summary["records_expected"],
        "pct_records": round(summary["pct_records"], 2),
    }
    header_needed = not history.exists()
    with history.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history_row))
        if header_needed:
            w.writeheader()
        w.writerow(history_row)

    print(f"\n  → {out} (+ append {history})")


if __name__ == "__main__":
    main()
