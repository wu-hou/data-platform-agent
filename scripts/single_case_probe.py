#!/usr/bin/env python3
"""Run a few single public test cases against the local agent and report tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from batch_eval_runner import fetch_health, load_jsonl, run_one_question


DEFAULT_CASE_IDS = [
    "easy_single_variable_stat_001",
    "medium_comparison_067",
    "hard_context_filter_372",
]


def trim_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": result.get("id"),
        "question": result.get("question"),
        "planning": result.get("planning"),
        "supporting_variables": result.get("supporting_variables"),
        "supporting_time_windows": result.get("supporting_time_windows"),
        "final_answer": result.get("final_answer"),
        "_meta": result.get("_meta", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe a few single cases before full evaluation.")
    parser.add_argument("--gold", required=True, help="Path to the public test JSONL file.")
    parser.add_argument("--api-url", default="http://127.0.0.1:5000/v1/agent/execute")
    parser.add_argument("--health-url", default="http://127.0.0.1:5000/health")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--user-id", default="probe_user")
    parser.add_argument("--session-prefix", default="probe")
    parser.add_argument("--ids", nargs="*", default=DEFAULT_CASE_IDS, help="Question ids to probe.")
    parser.add_argument("--output", help="Optional path to write the probe outputs as JSONL.")
    args = parser.parse_args()

    health = fetch_health(args.health_url, timeout=min(args.timeout, 10.0))
    print(json.dumps({"health": health}, ensure_ascii=False))

    rows = load_jsonl(Path(args.gold))
    by_id = {row["id"]: row for row in rows}
    selected: List[Dict[str, Any]] = []
    for question_id in args.ids:
        if question_id not in by_id:
            raise SystemExit(f"Question id not found: {question_id}")
        selected.append(by_id[question_id])

    outputs: List[Dict[str, Any]] = []
    for index, row in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {row['id']}")
        result = run_one_question(
            api_url=args.api_url,
            question_row=row,
            user_id=args.user_id,
            session_prefix=args.session_prefix,
            timeout=args.timeout,
        )
        outputs.append(result)
        print(json.dumps(trim_result(result), ensure_ascii=False, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for row in outputs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"written": str(output_path), "count": len(outputs)}, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
