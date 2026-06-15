#!/usr/bin/env python3
"""Batch-run the local agent on a JSONL dataset and evaluate the outputs.

This script is intentionally stdlib-only so it can run even when the agent
environment and the evaluator environment are different.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            rows.append(value)
    return rows


def post_json_stream(url: str, payload: Dict[str, Any], timeout: float):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout)


def parse_sse(response) -> Iterable[Dict[str, Any]]:
    event_name: Optional[str] = None
    data_lines: List[str] = []

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="ignore").rstrip("\r\n")
        if not line:
            if event_name:
                payload_text = "\n".join(data_lines).strip()
                payload = {}
                if payload_text:
                    try:
                        payload = json.loads(payload_text)
                    except json.JSONDecodeError:
                        payload = {"raw_data": payload_text}
                yield {"event": event_name, "data": payload}
            event_name = None
            data_lines = []
            continue

        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
            continue
        if line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())


def fetch_health(health_url: str, timeout: float) -> Dict[str, Any]:
    with urllib.request.urlopen(health_url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize_result(
    question_row: Dict[str, Any],
    final_payload: Dict[str, Any],
    event_trace: List[Dict[str, Any]],
) -> Dict[str, Any]:
    structured = final_payload.get("structured_result")
    if isinstance(structured, dict):
        result = dict(structured)
    else:
        result = {
            "planning": [],
            "intermediate_results": [],
            "supporting_variables": [],
            "supporting_time_windows": [],
            "final_answer": final_payload.get("final_answer"),
        }

    result["id"] = question_row.get("id")
    result["question"] = question_row.get("question")
    result.setdefault("planning", [])
    result.setdefault("intermediate_results", [])
    result.setdefault("supporting_variables", [])
    result.setdefault("supporting_time_windows", [])
    result.setdefault("final_answer", final_payload.get("final_answer"))
    result["_meta"] = {
        "event_count": len(event_trace),
        "completion_type": final_payload.get("completion_type"),
        "used_tools": result.get("used_tools", []),
        "used_endpoints": result.get("used_endpoints", []),
    }
    return result


def run_one_question(
    api_url: str,
    question_row: Dict[str, Any],
    user_id: str,
    session_prefix: str,
    timeout: float,
) -> Dict[str, Any]:
    payload = {
        "input": question_row["question"],
        "session_id": f"{session_prefix}-{question_row['id']}-{uuid4().hex[:8]}",
        "context": {},
        "user_id": user_id,
    }

    event_trace: List[Dict[str, Any]] = []
    final_payload: Optional[Dict[str, Any]] = None

    with post_json_stream(api_url, payload, timeout=timeout) as response:
        for event in parse_sse(response):
            event_trace.append(event)
            if event["event"] == "execution_error":
                raise RuntimeError(
                    f"{question_row['id']} failed: {event['data'].get('error') or event['data']}"
                )
            if event["event"] == "execution_complete":
                data = event["data"] or {}
                if data.get("completion_type") == "final_answer":
                    final_payload = data

    if final_payload is None:
        raise RuntimeError(f"{question_row['id']} did not produce a final_answer event")

    return normalize_result(question_row, final_payload, event_trace)


def maybe_run_evaluator(
    python_executable: str,
    evaluate_script: Optional[Path],
    gold_path: Path,
    result_path: Path,
) -> Optional[str]:
    if not evaluate_script:
        return None

    completed = subprocess.run(
        [
            python_executable,
            str(evaluate_script),
            "--gold",
            str(gold_path),
            "--agent-result",
            str(result_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0:
        raise RuntimeError(f"Evaluator failed:\n{output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-run the local agent and build evaluator JSONL.")
    parser.add_argument("--gold", required=True, help="Path to the public test/gold JSONL file.")
    parser.add_argument("--output", required=True, help="Path to write the generated result JSONL.")
    parser.add_argument("--api-url", default="http://127.0.0.1:5000/v1/agent/execute", help="Agent execute SSE endpoint.")
    parser.add_argument("--health-url", default="http://127.0.0.1:5000/health", help="Agent health endpoint.")
    parser.add_argument("--user-id", default="eval_user", help="User id passed to the agent.")
    parser.add_argument("--session-prefix", default="eval", help="Prefix used to create evaluation session ids.")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-question HTTP timeout in seconds.")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N questions when > 0.")
    parser.add_argument("--id", dest="question_id", help="Only run one question id.")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="Optional sleep between questions.")
    parser.add_argument("--evaluate-script", help="Optional path to evaluate.py. When set, run evaluation after generation.")
    args = parser.parse_args()

    gold_path = Path(args.gold).resolve()
    output_path = Path(args.output).resolve()
    evaluate_script = Path(args.evaluate_script).resolve() if args.evaluate_script else None

    try:
        health = fetch_health(args.health_url, timeout=min(args.timeout, 10.0))
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Local agent is not reachable at {args.health_url}: {exc}\n"
            "Start the agent service first, then rerun this script."
        ) from exc

    print(json.dumps({"health": health}, ensure_ascii=False))

    rows = load_jsonl(gold_path)
    if args.question_id:
        rows = [row for row in rows if row.get("id") == args.question_id]
        if not rows:
            raise SystemExit(f"Question id not found in {gold_path}: {args.question_id}")
    elif args.limit > 0:
        rows = rows[: args.limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8") as f:
        for index, row in enumerate(rows, 1):
            print(f"[{index}/{len(rows)}] {row['id']}")
            result = run_one_question(
                api_url=args.api_url,
                question_row=row,
                user_id=args.user_id,
                session_prefix=args.session_prefix,
                timeout=args.timeout,
            )
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            results.append(result)
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    print(json.dumps({"written": str(output_path), "count": len(results)}, ensure_ascii=False))

    evaluation_output = maybe_run_evaluator(
        python_executable=sys.executable,
        evaluate_script=evaluate_script,
        gold_path=gold_path,
        result_path=output_path,
    )
    if evaluation_output:
        print(evaluation_output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
