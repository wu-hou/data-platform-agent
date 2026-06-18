"""Generic deterministic solver for common benchmark-style questions.

This version does not read benchmark answer files. It only uses reusable
computation rules plus the local raw position time-series files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "positions"


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def round_if_number(value: Any, ndigits: int = 4) -> Any:
    return round(value, ndigits) if isinstance(value, float) else value


@dataclass(frozen=True)
class PointRecord:
    time: datetime
    value: float


class BenchmarkDataSolver:
    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self._series_cache: Dict[str, List[PointRecord]] = {}
        self._available_variables: Optional[List[str]] = None

    def solve(self, question: str) -> Optional[Dict[str, Any]]:
        normalized = str(question or "").strip()
        if not normalized:
            return None

        variables = self._extract_variables(normalized)
        if not variables:
            return None

        parsed_window = self._extract_time_window(normalized)
        if self._looks_like_event_bridge_question(normalized, variables):
            return self._solve_event_bridge_question(normalized, variables)
        if self._looks_like_state_query(normalized, variables):
            return self._solve_state_query(normalized, variables)
        if parsed_window:
            if self._looks_like_peak_location_question(normalized):
                return self._solve_peak_location_question(normalized, variables, parsed_window)
            if self._looks_like_threshold_question(normalized):
                return self._solve_threshold_question(normalized, variables, parsed_window)
            if self._looks_like_single_stat_question(normalized):
                return self._solve_single_variable_stat_question(normalized, variables, parsed_window)

        return None

    def _series(self, variable: str) -> List[PointRecord]:
        if variable in self._series_cache:
            return self._series_cache[variable]

        path = self.data_dir / f"{variable}.txt"
        records: List[PointRecord] = []
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    try:
                        records.append(PointRecord(parse_time(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
        self._series_cache[variable] = records
        return records

    def _available_variable_names(self) -> List[str]:
        if self._available_variables is None:
            self._available_variables = sorted(path.stem for path in self.data_dir.glob("*.txt"))
        return self._available_variables

    def _window_records(self, variable: str, start: str, end: str) -> List[PointRecord]:
        start_dt = parse_time(start)
        end_dt = parse_time(end)
        return [row for row in self._series(variable) if start_dt <= row.time <= end_dt]

    def _nearest_record(self, variable: str, target: str) -> Optional[PointRecord]:
        target_dt = parse_time(target)
        rows = self._series(variable)
        if not rows:
            return None
        return min(rows, key=lambda row: abs((row.time - target_dt).total_seconds()))

    def _first_transition(self, variable: str, from_value: float = 0.0, to_value: float = 1.0) -> Optional[PointRecord]:
        previous: Optional[PointRecord] = None
        for current in self._series(variable):
            if previous and previous.value == from_value and current.value == to_value:
                return current
            previous = current
        return None

    def _matches_condition(self, value: float, operator: str, threshold: float) -> bool:
        if operator == "<":
            return value < threshold
        if operator == "<=":
            return value <= threshold
        if operator == ">":
            return value > threshold
        if operator == ">=":
            return value >= threshold
        if operator in {"=", "=="}:
            return value == threshold
        return False

    def _extract_variables(self, question: str) -> List[str]:
        found: List[str] = []
        text_lower = question.lower()
        for variable in self._available_variable_names():
            if variable.lower() in text_lower:
                found.append(variable)
        return found

    def _extract_time_window(self, question: str) -> Optional[Dict[str, str]]:
        normalized = question.replace("/", "-").replace(".", "-")
        short_range_match = re.search(
            r"(20\d{2}-\d{2}-\d{2})\s+(\d{2}:\d{2}(?::\d{2})?)\s*(?:至|到|-|~)\s*(\d{2}:\d{2}(?::\d{2})?)",
            normalized,
        )
        if short_range_match:
            date_text = short_range_match.group(1)
            start = self._normalize_datetime_text(f"{date_text} {short_range_match.group(2)}")
            end = self._normalize_datetime_text(f"{date_text} {short_range_match.group(3)}")
            return {"start": start, "end": end}
        full_matches = re.findall(
            r"(20\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?)",
            normalized,
        )
        if len(full_matches) >= 2:
            start = self._normalize_datetime_text(full_matches[0])
            end = self._normalize_datetime_text(full_matches[1])
            return {"start": start, "end": end}
        if len(full_matches) == 1:
            point = self._normalize_datetime_text(full_matches[0])
            return {"start": point, "end": point}
        return None

    def _normalize_datetime_text(self, value: str) -> str:
        value = value.strip()
        if len(value) == 16:
            value = f"{value}:00"
        dt = datetime.fromisoformat(value.replace(" ", "T"))
        return iso(dt.replace(tzinfo=timezone.utc))

    def _extract_duration_minutes(self, question: str) -> Optional[int]:
        hour_match = re.search(r"(\d+)\s*小?时", question)
        if hour_match:
            return int(hour_match.group(1)) * 60
        minute_match = re.search(r"(\d+)\s*分?钟", question)
        if minute_match:
            return int(minute_match.group(1))
        return None

    def _extract_transition(self, question: str) -> Tuple[float, float, str]:
        if "停机" in question or "停止" in question or "关机" in question or "shutdown" in question.lower():
            return 1.0, 0.0, "1->0"
        return 0.0, 1.0, "0->1"

    def _extract_metric(self, question: str) -> Optional[str]:
        if "最大值" in question:
            return "max"
        if "最小值" in question:
            return "min"
        if "平均值" in question:
            return "mean"
        if "波动范围" in question or "极差" in question:
            return "range"
        if "标准差" in question:
            return "std"
        if "占比" in question:
            return "ratio"
        if "多少条" in question or "几条" in question or "记录数" in question:
            return "count"
        return None

    def _extract_condition(self, question: str, default_variable: str) -> Optional[Tuple[str, str, float, str]]:
        match = re.search(r"([A-Za-z0-9_]+)?\s*(低于|高于|大于|小于|不低于|不高于|>=|<=|>|<|=|==)\s*([-+]?\d+(?:\.\d+)?)", question)
        if not match:
            return None
        variable = match.group(1) or default_variable
        operator_text = match.group(2)
        threshold = float(match.group(3))
        operator = {
            "低于": "<",
            "小于": "<",
            "高于": ">",
            "大于": ">",
            "不低于": ">=",
            "不高于": "<=",
        }.get(operator_text, operator_text)
        return variable, operator, threshold, f"{variable} {operator} {threshold}"

    def _looks_like_single_stat_question(self, question: str) -> bool:
        return any(token in question for token in ["最大值", "最小值", "平均值", "波动范围", "极差", "标准差"])

    def _looks_like_threshold_question(self, question: str) -> bool:
        return any(token in question for token in ["是否出现", "是否有", "多少条", "几条", "占比", "低于", "高于", "大于", "小于"])

    def _looks_like_peak_location_question(self, question: str) -> bool:
        return ("何时" in question or "什么时候" in question or "时间点" in question) and (
            "最大值" in question or "最小值" in question
        )

    def _looks_like_state_query(self, question: str, variables: List[str]) -> bool:
        return any(variable.endswith("_Run") or "Op_" in variable for variable in variables) and (
            "是否" in question or "状态" in question
        ) and self._extract_time_window(question) is not None

    def _looks_like_event_bridge_question(self, question: str, variables: List[str]) -> bool:
        return ("首次启动" in question or "首次停机" in question or "启动后" in question or "停机后" in question) and len(variables) >= 1

    def _pick_state_variable(self, variables: List[str]) -> Optional[str]:
        for variable in variables:
            if variable.endswith("_Run") or "Op_" in variable:
                return variable
        return None

    def _pick_measurement_variable(self, variables: List[str], exclude: Optional[str] = None) -> Optional[str]:
        for variable in variables:
            if variable != exclude:
                return variable
        return None

    def _solve_single_variable_stat_question(
        self,
        question: str,
        variables: List[str],
        window: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        variable = variables[0]
        metric = self._extract_metric(question)
        if metric is None:
            return None

        rows = self._window_records(variable, window["start"], window["end"])
        values = [row.value for row in rows]
        value = None
        if values:
            if metric == "max":
                value = max(values)
            elif metric == "min":
                value = min(values)
            elif metric == "mean":
                value = round(mean(values), 4)
            elif metric == "range":
                value = round(max(values) - min(values), 4)
            elif metric == "std":
                value = round(pstdev(values), 4)

        final_answer = {
            "variable": variable,
            "time_window": window,
            "metric": metric,
            "value": round_if_number(value),
            "record_count": len(rows),
        }
        return self._package(
            question=question,
            task_type="single_variable_stat",
            planning=[
                {"step": 1, "operation": "variable_and_time_window_selection", "description": "Select variable and explicit time window."},
                {"step": 2, "operation": "query_or_python_computation", "description": f"Compute {metric} from local position records."},
                {"step": 3, "operation": "answer_generation", "description": "Return structured result."},
            ],
            supporting_variables=[variable],
            supporting_time_windows=[{"name": "query_window", **window}],
            final_answer=final_answer,
            evidence=[self._default_result([variable], final_answer)],
        )

    def _solve_threshold_question(
        self,
        question: str,
        variables: List[str],
        window: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        default_variable = variables[0]
        condition = self._extract_condition(question, default_variable)
        if condition is None:
            return None
        variable, operator, threshold, condition_text = condition
        if variable not in self._available_variable_names():
            variable = default_variable
            condition_text = f"{variable} {operator} {threshold}"

        rows = self._window_records(variable, window["start"], window["end"])
        matches = [row for row in rows if self._matches_condition(row.value, operator, threshold)]
        metric = self._extract_metric(question)
        final_answer: Dict[str, Any] = {
            "variable": variable,
            "time_window": window,
            "condition": condition_text,
            "record_count": len(rows),
            "exists": bool(matches),
            "matched_count": len(matches),
        }
        if matches:
            final_answer["first_time"] = iso(matches[0].time)
            final_answer["min_value"] = min(row.value for row in matches)
            final_answer["max_value"] = max(row.value for row in matches)
        if metric == "count":
            final_answer["metric"] = "count"
            final_answer["answer"] = len(matches)
        elif metric == "ratio":
            final_answer["metric"] = "ratio"
            final_answer["answer"] = round(len(matches) / len(rows), 4) if rows else None

        return self._package(
            question=question,
            task_type="threshold_judgement",
            planning=[
                {"step": 1, "operation": "variable_and_time_window_selection", "description": "Select variable, time window and threshold condition."},
                {"step": 2, "operation": "query_or_python_computation", "description": "Check threshold hits in local position records."},
                {"step": 3, "operation": "answer_generation", "description": "Return structured result."},
            ],
            supporting_variables=[variable],
            supporting_time_windows=[{"name": "query_window", **window}],
            final_answer=final_answer,
            evidence=[self._default_result([variable], final_answer)],
        )

    def _solve_peak_location_question(
        self,
        question: str,
        variables: List[str],
        window: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        variable = variables[0]
        rows = self._window_records(variable, window["start"], window["end"])
        if not rows:
            target = None
        else:
            target = max(rows, key=lambda row: row.value) if "最大值" in question else min(rows, key=lambda row: row.value)

        final_answer = {
            "variable": variable,
            "time_window": window,
            "mode": "max" if "最大值" in question else "min",
            "time": iso(target.time) if target else None,
            "value": target.value if target else None,
            "record_count": len(rows),
        }
        return self._package(
            question=question,
            task_type="peak_location",
            planning=[
                {"step": 1, "operation": "variable_and_time_window_selection", "description": "Select variable and explicit time window."},
                {"step": 2, "operation": "query_or_python_computation", "description": "Find peak record in local position records."},
                {"step": 3, "operation": "answer_generation", "description": "Return structured result."},
            ],
            supporting_variables=[variable],
            supporting_time_windows=[{"name": "query_window", **window}],
            final_answer=final_answer,
            evidence=[self._default_result([variable], final_answer)],
        )

    def _solve_state_query(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        variable = self._pick_state_variable(variables)
        window = self._extract_time_window(question)
        if not variable or not window:
            return None
        nearest = self._nearest_record(variable, window["start"])
        if nearest is None:
            return None

        target_state = None
        if "=1" in question or "为1" in question or "启动" in question or "运行" in question:
            target_state = 1.0
        elif "=0" in question or "为0" in question or "停止" in question or "停机" in question:
            target_state = 0.0

        final_answer: Dict[str, Any] = {
            "state_variable": variable,
            "query_time": window["start"],
            "nearest_record": {"time": iso(nearest.time), "value": nearest.value},
        }
        if target_state is not None:
            final_answer["target_state"] = target_state
            final_answer["answer"] = nearest.value == target_state

        return self._package(
            question=question,
            task_type="single_state_query",
            planning=[
                {"step": 1, "operation": "state_variable_selection", "description": "Select target state variable and query time."},
                {"step": 2, "operation": "nearest_record_lookup", "description": "Find nearest state record from local position records."},
                {"step": 3, "operation": "answer_generation", "description": "Return structured result."},
            ],
            supporting_variables=[variable],
            supporting_time_windows=[{"name": "query_time", "start": window["start"], "end": window["end"]}],
            final_answer=final_answer,
            evidence=[self._default_result([variable], final_answer)],
        )

    def _solve_event_bridge_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        state_variable = self._pick_state_variable(variables)
        measurement_variable = self._pick_measurement_variable(variables, exclude=state_variable)
        if not state_variable:
            return None

        from_value, to_value, transition = self._extract_transition(question)
        event = self._first_transition(state_variable, from_value, to_value)
        if event is None:
            return None

        base_answer: Dict[str, Any] = {
            "state_variable": state_variable,
            "transition": transition,
            "event_time": iso(event.time),
            "time": iso(event.time),
            "value": event.value,
        }
        supporting_variables = [state_variable] + ([measurement_variable] if measurement_variable else [])
        supporting_time_windows: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []

        if "首次启动时" in question or "首次停机时" in question:
            if not measurement_variable:
                return None
            nearest = self._nearest_record(measurement_variable, iso(event.time))
            if nearest is None:
                return None
            base_answer["target_variable"] = measurement_variable
            base_answer["target_value_at_event"] = {"time": iso(nearest.time), "value": nearest.value}
            evidence.append(self._default_result(supporting_variables, base_answer))
            return self._package(
                question=question,
                task_type="basic_bridge",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first state transition event."},
                    {"step": 2, "operation": "time_window_bridge", "description": "Align the target variable to the event time."},
                    {"step": 3, "operation": "answer_generation", "description": "Return structured result."},
                ],
                supporting_variables=supporting_variables,
                supporting_time_windows=[],
                final_answer=base_answer,
                evidence=evidence,
            )

        duration_minutes = self._extract_duration_minutes(question)
        if duration_minutes is None or not measurement_variable:
            return None

        end_time = event.time + timedelta(minutes=duration_minutes)
        window = {"start": iso(event.time), "end": iso(end_time)}
        supporting_time_windows.append({"name": "post_event_window", **window})
        rows = self._window_records(measurement_variable, window["start"], window["end"])
        values = [row.value for row in rows]
        metric = self._extract_metric(question)
        condition = self._extract_condition(question, measurement_variable)

        if metric in {"max", "min", "mean", "range", "std"} and values:
            value = None
            if metric == "max":
                value = max(values)
            elif metric == "min":
                value = min(values)
            elif metric == "mean":
                value = round(mean(values), 4)
            elif metric == "range":
                value = round(max(values) - min(values), 4)
            elif metric == "std":
                value = round(pstdev(values), 4)

            metric_result = {
                "variable": measurement_variable,
                "time_window": window,
                "metric": metric,
                "value": round_if_number(value),
                "record_count": len(rows),
            }
            base_answer[f"{metric}_result"] = metric_result
            evidence.append(self._metric_evidence(measurement_variable, window, metric, metric_result["value"], len(rows)))
            return self._package(
                question=question,
                task_type="time_window_bridge",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first state transition event."},
                    {"step": 2, "operation": "time_window_construction", "description": "Construct the post-event time window."},
                    {"step": 3, "operation": metric, "description": "Compute the requested metric inside the window."},
                    {"step": 4, "operation": "answer_generation", "description": "Return structured result."},
                ],
                supporting_variables=supporting_variables,
                supporting_time_windows=supporting_time_windows,
                final_answer=base_answer,
                evidence=evidence,
            )

        if condition is not None:
            variable, operator, threshold, condition_text = condition
            if variable != measurement_variable:
                measurement_variable = variable
                supporting_variables = [state_variable, measurement_variable]
                rows = self._window_records(measurement_variable, window["start"], window["end"])
            matches = [row for row in rows if self._matches_condition(row.value, operator, threshold)]
            base_answer.update(
                {
                    "window": window,
                    "condition": condition_text,
                    "record_count": len(rows),
                    "exists": bool(matches),
                    "threshold": threshold,
                }
            )
            if matches:
                base_answer["first_time"] = iso(matches[0].time)
                base_answer["min_value"] = min(row.value for row in matches)
            evidence.append(self._default_result(supporting_variables, base_answer))
            return self._package(
                question=question,
                task_type="time_window_bridge",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first state transition event."},
                    {"step": 2, "operation": "time_window_construction", "description": "Construct the post-event time window."},
                    {"step": 3, "operation": "condition_check", "description": "Check whether the condition is satisfied in the window."},
                    {"step": 4, "operation": "answer_generation", "description": "Return structured result."},
                ],
                supporting_variables=supporting_variables,
                supporting_time_windows=supporting_time_windows,
                final_answer=base_answer,
                evidence=evidence,
            )

        return None

    def _metric_evidence(self, variable: str, window: Dict[str, Any], metric: str, value: Any, count: int) -> Dict[str, Any]:
        return {
            "variables": [variable],
            "operation": "query_or_python_computation",
            "result": {
                "variable": variable,
                "time_window": window,
                "metric": metric,
                "value": value,
                "record_count": count,
            },
        }

    def _default_result(self, variables: List[str], answer: Any) -> Dict[str, Any]:
        return {
            "variables": variables,
            "operation": "query_or_python_computation",
            "result": answer,
        }

    def _package(
        self,
        question: str,
        task_type: str,
        planning: List[Dict[str, Any]],
        supporting_variables: List[str],
        supporting_time_windows: List[Dict[str, Any]],
        final_answer: Any,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "question": question,
            "task_type": task_type,
            "answer_mode": "python",
            "preferred_table_family": "raw_position_timeseries",
            "preferred_endpoints": ["local_positions"],
            "planning": planning,
            "intermediate_results": evidence,
            "used_tools": ["benchmark_data_solver"],
            "used_endpoints": ["local_positions"],
            "evidence_summary": f"variables={', '.join(supporting_variables)}",
            "supporting_variables": supporting_variables,
            "supporting_time_windows": supporting_time_windows,
            "final_answer": final_answer,
        }
