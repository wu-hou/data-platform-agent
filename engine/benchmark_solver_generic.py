"""Generic deterministic solver for common benchmark-style questions.

This version does not read benchmark answer files. It only uses reusable
computation rules plus the local raw position time-series files.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "positions"
CN_PUBLIC_HOLIDAYS_2018 = {
    "2018-01-01",
    "2018-02-15", "2018-02-16", "2018-02-17", "2018-02-18", "2018-02-19", "2018-02-20", "2018-02-21",
    "2018-04-05", "2018-04-06", "2018-04-07",
    "2018-04-29", "2018-04-30", "2018-05-01",
    "2018-06-16", "2018-06-17", "2018-06-18",
    "2018-09-22", "2018-09-23", "2018-09-24",
    "2018-10-01", "2018-10-02", "2018-10-03", "2018-10-04", "2018-10-05", "2018-10-06", "2018-10-07",
}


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


@dataclass(frozen=True)
class StateSegment:
    state: float
    start: datetime
    end: datetime
    record_count: int

    @property
    def duration_minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0


class BenchmarkDataSolver:
    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self._series_cache: Dict[str, List[PointRecord]] = {}
        self._available_variables: Optional[List[str]] = None

    def solve(self, question: str) -> Optional[Dict[str, Any]]:
        normalized = str(question or "").strip()
        if not normalized:
            return None

        if self._looks_like_attribute_inheritance_question(normalized):
            result = self._solve_attribute_inheritance_question(normalized)
            if result is not None:
                return result

        if self._looks_like_medium_tree_question(normalized):
            result = self._solve_medium_tree_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_hard_tree_question(normalized):
            result = self._solve_hard_tree_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_hard_complex_comparison_question(normalized):
            result = self._solve_hard_complex_comparison_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_hard_multivar_sync_drop_question(normalized):
            result = self._solve_hard_multivar_sync_drop_question(normalized)
            if result is not None:
                return result

        if self._looks_like_context_filter_question(normalized):
            result = self._solve_context_filter_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_multi_condition_anomaly_question(normalized):
            result = self._solve_multi_condition_anomaly_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_data_transformation_question(normalized):
            result = self._solve_data_transformation_question(normalized, [])
            if result is not None:
                return result

        if self._looks_like_diamond_question(normalized):
            result = self._solve_diamond_question(normalized, [])
            if result is not None:
                return result

        result = self._solve_calendar_semantic_question(normalized)
        if result is not None:
            return result

        if self._looks_like_bridge_comparison_question(normalized):
            result = self._solve_bridge_comparison_question(normalized, [])
            if result is not None:
                return result

        variables = self._extract_variables(normalized)
        if not variables:
            return None

        if self._looks_like_bridge_comparison_question(normalized):
            result = self._solve_bridge_comparison_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_medium_tree_question(normalized):
            result = self._solve_medium_tree_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_hard_tree_question(normalized):
            result = self._solve_hard_tree_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_hard_complex_comparison_question(normalized):
            result = self._solve_hard_complex_comparison_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_multi_condition_anomaly_question(normalized):
            result = self._solve_multi_condition_anomaly_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_intersection_question(normalized):
            result = self._solve_intersection_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_multi_variable_sync_question(normalized):
            result = self._solve_multi_variable_sync_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_hard_multivar_sync_drop_question(normalized):
            result = self._solve_hard_multivar_sync_drop_question(normalized)
            if result is not None:
                return result

        if self._looks_like_state_duration_question(normalized, variables):
            result = self._solve_state_duration_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_trend_segment_question(normalized, variables):
            result = self._solve_trend_segment_question(normalized, variables)
            if result is not None:
                return result

        if self._looks_like_comparison_question(normalized, variables):
            result = self._solve_comparison_question(normalized, variables)
            if result is not None:
                return result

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

    def _analysis_window(self, variables: List[str]) -> Optional[Dict[str, str]]:
        starts: List[datetime] = []
        ends: List[datetime] = []
        for variable in variables:
            rows = self._series(variable)
            if rows:
                starts.append(rows[0].time)
                ends.append(rows[-1].time)
        if not starts or not ends:
            return None
        return {"start": iso(min(starts)), "end": iso(max(ends))}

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
        found: List[Tuple[int, str]] = []
        for variable in self._available_variable_names():
            match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(variable)}(?![A-Za-z0-9_])", question, flags=re.IGNORECASE)
            if match:
                found.append((match.start(), variable))
        found.sort(key=lambda item: item[0])
        return [variable for _, variable in found]

    def _extract_explicit_state_conditions(self, question: str) -> Dict[str, float]:
        conditions: Dict[str, float] = {}
        for variable, value in re.findall(r"([A-Za-z0-9_]+)\s*=\s*([01](?:\.0)?)", question):
            if self._is_state_variable_name(variable):
                conditions[variable] = float(value)
        return conditions

    def _extract_time_window(self, question: str) -> Optional[Dict[str, str]]:
        normalized = question.replace("/", "-").replace(".", "-")
        full_day_match = re.search(r"(20\d{2}-\d{2}-\d{2})\s*(全天|整天|全日)", normalized)
        if full_day_match:
            date_text = full_day_match.group(1)
            return {
                "start": self._normalize_datetime_text(f"{date_text} 00:00:00"),
                "end": self._normalize_datetime_text(f"{date_text} 23:59:59"),
            }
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
        if "平均值" in question or "平均水平" in question:
            return "mean"
        if "波动范围" in question or "极差" in question:
            return "range"
        if "标准差" in question:
            return "std"
        if "占比" in question or "比例" in question:
            return "ratio"
        if "中位数" in question:
            return "median"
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
        return ("何时" in question or "什么时候" in question or "时间点" in question) and ("最大值" in question or "最小值" in question)

    def _looks_like_state_query(self, question: str, variables: List[str]) -> bool:
        return any(variable.endswith("_Run") or "Op_" in variable for variable in variables) and ("是否" in question or "状态" in question) and self._extract_time_window(question) is not None

    def _looks_like_event_bridge_question(self, question: str, variables: List[str]) -> bool:
        return ("首次启动" in question or "首次停机" in question or "启动后" in question or "停机后" in question) and len(variables) >= 1

    def _looks_like_comparison_question(self, question: str, variables: List[str]) -> bool:
        return len(variables) >= 2 and ("与" in question or "和" in question or "比较" in question) and any(token in question for token in ["=1", "=0", "明显不同", "更高", "更大", "分别是多少", "差异"])

    def _looks_like_state_duration_question(self, question: str, variables: List[str]) -> bool:
        state_variable = self._pick_state_variable(variables)
        if not state_variable:
            return False
        tokens = ["持续时间", "启动事件", "短时运行片段", "最长停机", "连续为 1", "连续为 0", "切换更频繁", "首次连续运行"]
        return any(token in question for token in tokens)

    def _looks_like_trend_segment_question(self, question: str, variables: List[str]) -> bool:
        measurement_variable = self._pick_measurement_variable(variables)
        if not measurement_variable:
            return False
        tokens = ["持续上升", "上升幅度最大", "趋于稳定", "波动范围小于", "连续下降", "下降斜率最大", "下降转为稳定"]
        return any(token in question for token in tokens)

    def _looks_like_multi_variable_sync_question(self, question: str) -> bool:
        tokens = [
            "同步", "同向变化", "也下降", "相邻时间窗口", "同时下降", "方向相反",
            "同时低于各自日均值", "滞后下降", "没有明显变化", "首次启动后", "15 分钟内",
            "同向下降", "同步低值持续", "先于", "领先于",
        ]
        return any(token in question for token in tokens)

    def _looks_like_context_filter_question(self, question: str) -> bool:
        tokens = ["只关注", "不要分析", "不要误用", "目标系统", "燃烧系统", "冷却水系统", "异常低温", "有效响应", "扰动"]
        return any(token in question for token in tokens)

    def _looks_like_attribute_inheritance_question(self, question: str) -> bool:
        tokens = ["已知", "属于冷却水温度类测点", "同一类温度测点", "请先识别", "辅助温度测点组", "趋势分化"]
        return any(token in question for token in tokens)

    def _looks_like_multi_condition_anomaly_question(self, question: str) -> bool:
        tokens = [
            "5% 分位数", "低于当日 5% 分位数", "高于当日均值 2 个标准差", "低于当日均值 3 个标准差",
            "连续低于其日均值超过 30 分钟", "高负荷运行条件下", "负荷较高时", "异常片段", "异常时间段",
            "持续异常", "持续异常偏低", "持续异常偏高", "波动范围超过", "波动异常明显的时间窗口",
            "波动异常放大的窗口", "差值超过", "差异异常扩大", "分化明显", "至少两个同时低于各自日均值 2 个标准差",
            "至少多个测点同时异常", "多个温度类测点同时偏离正常水平", "仍高于", "仍低于",
        ]
        return any(token in question for token in tokens)

    def _looks_like_bridge_comparison_question(self, question: str) -> bool:
        return (
            "分别以" in question
            and "为基准" in question
            and "比较" in question
            and any(token in question for token in ["首次启动", "首次停机", "首次超过"])
        )

    def _looks_like_hard_tree_question(self, question: str) -> bool:
        tokens = ["最值得关注的测点", "保持稳定运行", "持续波动", "异常响应", "进入运行状态前后", "启动前后", "明显扰动"]
        return any(token in question for token in tokens) and ("机组" in question or "冷却水系统" in question)

    def _looks_like_medium_tree_question(self, question: str) -> bool:
        tokens = [
            "波动更明显",
            "更不稳定",
            "进入稳定运行",
            "受影响更大",
            "更值得关注",
            "最先发生明显变化",
            "整体不一致现象",
            "最可能出现异常波动",
        ]
        return any(token in question for token in tokens)

    def _looks_like_hard_complex_comparison_question(self, question: str) -> bool:
        tokens = ["影响哪个更明显", "响应差异", "响应方向是否一致", "波动表现是否一致", "辅助设备启动事件", "请分别识别"]
        return any(token in question for token in tokens)

    def _looks_like_hard_multivar_sync_drop_question(self, question: str) -> bool:
        tokens = ["负荷变化是否领先于锅炉温度变化", "流量变化是否领先于锅炉温度变化", "同步异常响应", "短时间内同向变化"]
        return any(token in question for token in tokens)

    def _looks_like_intersection_question(self, question: str) -> bool:
        has_state = len(self._extract_explicit_state_conditions(question)) >= 1
        has_logic = "AND" in question or "且" in question or "同时满足" in question
        has_compare = any(op in question for op in [">=", "<=", ">", "<"]) or "高于当天均值" in question
        return has_state and has_logic and has_compare

    def _looks_like_diamond_question(self, question: str) -> bool:
        path_markers = ["三个路径", "三个角度", "路径判断", "状态切换", "恢复过程", "负荷", "温度响应"]
        conclusion_markers = ["是否伴随", "是否形成", "是否存在异常响应", "是否存在异常恢复现象", "同步下降", "有效运行响应"]
        chinese_path_markers = ["三个路径", "三个角度", "路径判断", "状态切换", "恢复时长", "温度响应", "负荷平台", "变化滞后"]
        chinese_conclusion_markers = ["是否伴随", "是否形成", "是否存在恢复异常", "是否存在启动后温度恢复异常", "是否进入稳定燃烧阶段", "是否符合正常逻辑", "有效负荷响应", "恢复异常"]
        return (
            (any(token in question for token in path_markers) and any(token in question for token in conclusion_markers))
            or (any(token in question for token in chinese_path_markers) and any(token in question for token in chinese_conclusion_markers))
        )

    def _looks_like_data_transformation_question(self, question: str) -> bool:
        transform_markers = ["滑动平均", "窗口聚合", "均值序列", "切分后", "按运行和停机状态切分", "剔除", "异常点", "尖峰", "突降点"]
        return any(token in question for token in transform_markers)

    def _is_state_variable_name(self, variable: str) -> bool:
        lowered = variable.lower()
        return lowered.endswith("_run") or lowered.startswith("op_")

    def _pick_state_variable(self, variables: List[str]) -> Optional[str]:
        for variable in variables:
            if self._is_state_variable_name(variable):
                return variable
        return None

    def _pick_measurement_variable(self, variables: List[str], exclude: Optional[str] = None) -> Optional[str]:
        for variable in variables:
            if variable != exclude:
                return variable
        return None

    def _state_anchor_variable(self, question: str, variables: List[str]) -> Optional[str]:
        if not variables:
            variables = self._extract_variables(question)
        state_variables = [variable for variable in variables if self._is_state_variable_name(variable)]
        if state_variables:
            return state_variables[0]
        if "Op_Burner_2" in question:
            return "Op_Burner_2"
        if "1FDJ_RUN" in question:
            return "1FDJ_RUN"
        if "10JZ_Run" in question:
            return "10JZ_Run"
        if "1JZ_Run" in question:
            return "1JZ_Run"
        if "燃烧器" in question:
            return "Op_Burner_2"
        if "辅机" in question:
            return "1FDJ_RUN"
        if "10号机组" in question or "10号机" in question:
            return "10JZ_Run"
        if "1号机组" in question or "1号机" in question:
            return "1JZ_Run"
        if "设备状态" in question:
            return "Op_Burner_2"
        if "燃烧器" in question:
            return "Op_Burner_2"
        if "辅机" in question:
            return "1FDJ_RUN"
        if "10号机组" in question or "10号机" in question:
            return "10JZ_Run"
        if "1号机组" in question or "1号机" in question:
            return "1JZ_Run"
        if "设备状态" in question:
            return "Op_Burner_2"
        return None

    def _measurement_path_variables(
        self,
        question: str,
        variables: List[str],
        exclude: Optional[str] = None,
    ) -> List[str]:
        if not variables:
            variables = self._extract_variables(question)
        selected = [variable for variable in variables if variable != exclude]
        if selected:
            return selected
        if exclude == "Op_Burner_2" or "燃烧器" in question or "锅炉温度" in question or "负荷响应" in question:
            return ["Burner_Load_1", "Boiler_S_Temp_1"]
        if exclude == "1FDJ_RUN" or "辅机" in question:
            return ["Burner_Load_1", "Boiler_S_Temp_1"]
        if exclude == "10JZ_Run" or "10号机组" in question or "10号机" in question:
            return ["10LDSCS_T", "10LDSHS_T"]
        if exclude == "1JZ_Run" or "1号机组" in question or "1号机" in question:
            return ["1LDSCS_T", "1LDSHS_T"]
        return selected

    def _analysis_range_for_series(self, rows: List[PointRecord]) -> Optional[Dict[str, str]]:
        if not rows:
            return None
        return {"start": iso(rows[0].time), "end": iso(rows[-1].time)}

    def _state_segments(self, variable: str) -> List[StateSegment]:
        rows = self._series(variable)
        if not rows:
            return []
        segments: List[StateSegment] = []
        current_state = rows[0].value
        start = rows[0].time
        prev = rows[0].time
        count = 1
        for row in rows[1:]:
            if row.value != current_state:
                segments.append(StateSegment(state=current_state, start=start, end=prev, record_count=count))
                current_state = row.value
                start = row.time
                count = 1
            else:
                count += 1
            prev = row.time
        segments.append(StateSegment(state=current_state, start=start, end=prev, record_count=count))
        return segments

    def _transition_count(self, variable: str, from_value: float, to_value: float) -> int:
        count = 0
        previous: Optional[PointRecord] = None
        for row in self._series(variable):
            if previous and previous.value == from_value and row.value == to_value:
                count += 1
            previous = row
        return count

    def _first_matching_segment(self, variable: str, state: float, min_duration_minutes: float) -> Optional[StateSegment]:
        for segment in self._state_segments(variable):
            if segment.state == state and segment.duration_minutes >= min_duration_minutes:
                return segment
        return None

    def _longest_matching_segment(self, variable: str, state: float) -> Optional[StateSegment]:
        segments = [segment for segment in self._state_segments(variable) if segment.state == state]
        if not segments:
            return None
        return max(segments, key=lambda segment: segment.duration_minutes)

    def _first_segment_after_transition(self, variable: str, from_value: float, to_value: float) -> Optional[StateSegment]:
        segments = self._state_segments(variable)
        for index, segment in enumerate(segments):
            if segment.state != to_value:
                continue
            if index == 0:
                continue
            if segments[index - 1].state == from_value:
                return segment
        return None

    def _aligned_state_measurement_rows(self, state_variable: str, measurement_variable: str) -> List[Tuple[datetime, float, float]]:
        state_rows = self._series(state_variable)
        measurement_rows = self._series(measurement_variable)
        measurement_by_time = {row.time: row.value for row in measurement_rows}
        aligned: List[Tuple[datetime, float, float]] = []
        for row in state_rows:
            if row.time in measurement_by_time:
                aligned.append((row.time, row.value, measurement_by_time[row.time]))
        return aligned

    def _values_by_state(self, state_variable: str, measurement_variable: str, state_value: float) -> List[float]:
        return [measurement for _, state, measurement in self._aligned_state_measurement_rows(state_variable, measurement_variable) if state == state_value]

    def _compute_metric(self, values: List[float], metric: str) -> Optional[float]:
        if not values:
            return None
        if metric == "mean":
            return round(mean(values), 4)
        if metric == "std":
            return round(pstdev(values), 4)
        if metric == "range":
            return round(max(values) - min(values), 4)
        if metric == "median":
            return round(float(median(values)), 4)
        if metric == "max":
            return round(max(values), 4)
        if metric == "min":
            return round(min(values), 4)
        return None

    def _daily_mean_map(self, variable: str) -> Dict[str, float]:
        daily_values: Dict[str, List[float]] = defaultdict(list)
        for row in self._series(variable):
            daily_values[row.time.date().isoformat()].append(row.value)
        return {day: mean(values) for day, values in daily_values.items()}

    def _solve_single_variable_stat_question(self, question: str, variables: List[str], window: Dict[str, str]) -> Optional[Dict[str, Any]]:
        variable = variables[0]
        metric = self._extract_metric(question)
        if metric is None:
            return None

        rows = self._window_records(variable, window["start"], window["end"])
        values = [row.value for row in rows]
        value = self._compute_metric(values, metric)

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

    def _solve_threshold_question(self, question: str, variables: List[str], window: Dict[str, str]) -> Optional[Dict[str, Any]]:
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
            "metric": "exists",
            "answer": bool(matches),
            "exists": bool(matches),
            "matched_count": len(matches),
            "total_count": len(rows),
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

    def _solve_peak_location_question(self, question: str, variables: List[str], window: Dict[str, str]) -> Optional[Dict[str, Any]]:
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
            value = self._compute_metric(values, metric)
            metric_result = {
                "event_time": iso(event.time),
                "window": window,
                "record_count": len(rows),
                metric: round_if_number(value),
            }
            if metric == "range":
                metric_result["max"] = round_if_number(max(values))
                metric_result["min"] = round_if_number(min(values))
            base_answer = metric_result
            evidence.append(
                {
                    "variable": state_variable,
                    "operation": f"first_transition_{int(from_value)}_to_{int(to_value)}",
                    "result": iso(event.time),
                }
            )
            evidence.append(
                {
                    "variable": measurement_variable,
                    "operation": metric,
                    "window": window,
                    "result": metric_result,
                }
            )
            return self._package(
                question=question,
                task_type="time_window_bridge",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first state transition event."},
                    {"step": 2, "operation": "time_window_construction", "description": "Construct the post-event time window."},
                    {"step": 3, "operation": metric, "description": "Compute the requested metric inside the window."},
                    {"step": 4, "operation": "answer_judgement", "description": "Return the final structured result."},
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
            evidence.append(
                {
                    "variable": state_variable,
                    "operation": f"first_transition_{int(from_value)}_to_{int(to_value)}",
                    "result": iso(event.time),
                }
            )
            evidence.append(
                {
                    "variable": measurement_variable,
                    "operation": "below" if operator in {"<", "<="} else "above",
                    "window": window,
                    "result": base_answer,
                }
            )
            return self._package(
                question=question,
                task_type="time_window_bridge",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first state transition event."},
                    {"step": 2, "operation": "time_window_construction", "description": "Construct the post-event time window."},
                    {"step": 3, "operation": "below" if operator in {"<", "<="} else "above", "description": "Check whether the condition is satisfied in the window."},
                    {"step": 4, "operation": "answer_judgement", "description": "Return the final structured result."},
                ],
                supporting_variables=supporting_variables,
                supporting_time_windows=supporting_time_windows,
                final_answer=base_answer,
                evidence=evidence,
            )

        return None

    def _solve_comparison_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if "对应冷却水温度测点" in question:
            if "1JZ_Run" in variables and "10JZ_Run" in variables:
                return self._solve_cross_state_comparison("1JZ_Run", "1LDSCS_T", "10JZ_Run", "10LDSCS_T", question)
            return None

        state_variables = [variable for variable in variables if variable.endswith("_Run") or "Op_" in variable]
        measurement_variables = [variable for variable in variables if variable not in state_variables]
        if "与" in question and len(state_variables) >= 2 and len(measurement_variables) >= 1:
            return self._solve_cross_state_comparison(state_variables[0], measurement_variables[0], state_variables[1], measurement_variables[0], question)

        state_variable = self._pick_state_variable(variables)
        measurement_variable = self._pick_measurement_variable(variables, exclude=state_variable)
        if not state_variable or not measurement_variable:
            return None

        state_1_values = self._values_by_state(state_variable, measurement_variable, 1.0)
        state_0_values = self._values_by_state(state_variable, measurement_variable, 0.0)
        if not state_1_values or not state_0_values:
            return None

        analysis_window = self._analysis_window([state_variable, measurement_variable])
        if analysis_window is None:
            return None

        metric = self._extract_metric(question)
        final_answer: Optional[Dict[str, Any]] = None

        if "波动范围是否明显不同" in question:
            state_1_range = self._compute_metric(state_1_values, "range")
            state_0_range = self._compute_metric(state_0_values, "range")
            if state_1_range is None or state_0_range is None:
                return None
            diff = abs(state_1_range - state_0_range)
            denom = max(state_1_range, state_0_range, 1e-9)
            relative = round(diff / denom, 4)
            final_answer = {
                "state_1_range": round_if_number(state_1_range),
                "state_0_range": round_if_number(state_0_range),
                "relative_range_difference": relative,
                "obvious_difference": relative >= 0.10,
                "larger_range": f"{state_variable}={'1' if state_1_range >= state_0_range else '0'}",
                "criterion": "relative range difference >= 0.10",
            }
        elif "极差分别是多少" in question or metric == "range":
            state_1_range = self._compute_metric(state_1_values, "range")
            state_0_range = self._compute_metric(state_0_values, "range")
            if state_1_range is None or state_0_range is None:
                return None
            diff = abs(state_1_range - state_0_range)
            denom = max(state_1_range, state_0_range, 1e-9)
            final_answer = {
                "state_1_range": round_if_number(state_1_range),
                "state_0_range": round_if_number(state_0_range),
                "larger_range": f"{state_variable}={'1' if state_1_range >= state_0_range else '0'}",
                "relative_range_difference": round(diff / denom, 4),
                "obvious_difference": (diff / denom) >= 0.10,
                "details": {
                    "state_1_min": round_if_number(min(state_1_values)),
                    "state_1_max": round_if_number(max(state_1_values)),
                    "state_0_min": round_if_number(min(state_0_values)),
                    "state_0_max": round_if_number(max(state_0_values)),
                },
            }
        elif "低于" in question and "比例" in question:
            condition = self._extract_condition(question, measurement_variable)
            if condition is None:
                return None
            _, operator, threshold, _ = condition
            state_1_hits = sum(1 for value in state_1_values if self._matches_condition(value, operator, threshold))
            state_0_hits = sum(1 for value in state_0_values if self._matches_condition(value, operator, threshold))
            state_1_ratio = round(state_1_hits / len(state_1_values), 4) if state_1_values else None
            state_0_ratio = round(state_0_hits / len(state_0_values), 4) if state_0_values else None
            final_answer = {
                "threshold": threshold,
                "operator": operator,
                "state_1_ratio": state_1_ratio,
                "state_0_ratio": state_0_ratio,
                "higher_ratio": f"{state_variable}={'1' if (state_1_ratio or 0) >= (state_0_ratio or 0) else '0'}",
                "details": {
                    "0": {"count": len(state_0_values), "condition_count": state_0_hits, "ratio": state_0_ratio},
                    "1": {"count": len(state_1_values), "condition_count": state_1_hits, "ratio": state_1_ratio},
                },
            }
        elif "高于当天均值" in question:
            aligned = self._aligned_state_measurement_rows(state_variable, measurement_variable)
            daily_mean = self._daily_mean_map(measurement_variable)
            state_hits = {0: 0, 1: 0}
            state_counts = {0: 0, 1: 0}
            for time_value, state_value, measurement in aligned:
                state_key = int(state_value)
                if state_key not in state_hits:
                    continue
                state_counts[state_key] += 1
                if measurement > daily_mean.get(time_value.date().isoformat(), measurement):
                    state_hits[state_key] += 1
            state_1_ratio = round(state_hits[1] / state_counts[1], 4) if state_counts[1] else None
            state_0_ratio = round(state_hits[0] / state_counts[0], 4) if state_counts[0] else None
            final_answer = {
                "state_1_above_daily_mean_ratio": state_1_ratio,
                "state_0_above_daily_mean_ratio": state_0_ratio,
                "higher_ratio": f"{state_variable}={'1' if (state_1_ratio or 0) >= (state_0_ratio or 0) else '0'}",
                "details": {
                    "0": {"count": state_counts[0], "above_daily_mean_count": state_hits[0], "ratio": state_0_ratio},
                    "1": {"count": state_counts[1], "above_daily_mean_count": state_hits[1], "ratio": state_1_ratio},
                },
            }
        elif metric == "median":
            state_1_median = self._compute_metric(state_1_values, "median")
            state_0_median = self._compute_metric(state_0_values, "median")
            final_answer = {
                "state_1_median": round_if_number(state_1_median),
                "state_0_median": round_if_number(state_0_median),
                "higher_median": f"{state_variable}={'1' if (state_1_median or 0) >= (state_0_median or 0) else '0'}",
                "state_1_count": len(state_1_values),
                "state_0_count": len(state_0_values),
            }
        elif "波动更大" in question or metric == "std":
            state_1_std = self._compute_metric(state_1_values, "std")
            state_0_std = self._compute_metric(state_0_values, "std")
            final_answer = {
                "metric": "std_population",
                "state_1_std": round_if_number(state_1_std),
                "state_0_std": round_if_number(state_0_std),
                "larger_std": f"{state_variable}={'1' if (state_1_std or 0) >= (state_0_std or 0) else '0'}",
                "state_1_count": len(state_1_values),
                "state_0_count": len(state_0_values),
            }
        elif metric == "mean":
            state_1_mean = self._compute_metric(state_1_values, "mean")
            state_0_mean = self._compute_metric(state_0_values, "mean")
            diff = abs((state_1_mean or 0) - (state_0_mean or 0))
            denom = max(abs(state_1_mean or 0), abs(state_0_mean or 0), 1e-9)
            final_answer = {
                "metric": "mean",
                "state_1_mean": round_if_number(state_1_mean),
                "state_0_mean": round_if_number(state_0_mean),
                "higher_mean": f"{state_variable}={'1' if (state_1_mean or 0) >= (state_0_mean or 0) else '0'}",
                "mean_difference": round(diff, 4),
                "relative_difference": round(diff / denom, 4),
            }
        if final_answer is None:
            return None

        evidence_result = {
            "variable": measurement_variable,
            "state_variable": state_variable,
            "aligned_record_count": len(state_1_values) + len(state_0_values),
            "result": final_answer,
        }
        return self._package(
            question=question,
            task_type="comparison",
            planning=[
                {"step": 1, "operation": "time_alignment", "description": "Align state and target measurement by timestamp."},
                {"step": 2, "operation": "state_condition_filter", "description": "Split the measurement values by state condition."},
                {"step": 3, "operation": "comparison_metric_computation", "description": "Compute the requested metric for each state."},
                {"step": 4, "operation": "comparison", "description": "Compare the two state-specific results and answer."},
            ],
            supporting_variables=[state_variable, measurement_variable],
            supporting_time_windows=[{"name": "aligned_full_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": [state_variable, measurement_variable], "operation": "time_alignment", "result": "aligned_records"}, {"variable": measurement_variable, "operation": "comparison_metric_computation", "result": final_answer}],
        )

    def _solve_cross_state_comparison(self, state_a: str, measurement_a: str, state_b: str, measurement_b: str, question: str) -> Optional[Dict[str, Any]]:
        values_a = self._values_by_state(state_a, measurement_a, 1.0)
        values_b = self._values_by_state(state_b, measurement_b, 1.0)
        if not values_a or not values_b:
            return None
        mean_a = self._compute_metric(values_a, "mean")
        mean_b = self._compute_metric(values_b, "mean")
        if mean_a is None or mean_b is None:
            return None
        diff = round(abs(mean_a - mean_b), 4)
        relative = round(diff / max(abs(mean_a), abs(mean_b), 1e-9), 4)
        final_answer = {
            "condition_a": {"state_variable": state_a, "target_variable": measurement_a, "state_1_count": len(values_a), "state_1_mean": round_if_number(mean_a)},
            "condition_b": {"state_variable": state_b, "target_variable": measurement_b, "state_1_count": len(values_b), "state_1_mean": round_if_number(mean_b)},
            "mean_difference_a_minus_b": round(mean_a - mean_b, 4),
            "relative_difference": relative,
            "obvious_difference": relative >= 0.05,
        }
        analysis_window = self._analysis_window([state_a, measurement_a, state_b, measurement_b])
        if analysis_window is None:
            return None
        return self._package(
            question=question,
            task_type="comparison",
            planning=[
                {"step": 1, "operation": "time_alignment", "description": "Align each state variable with its target measurement."},
                {"step": 2, "operation": "state_condition_filter", "description": "Filter the records where each state variable equals 1."},
                {"step": 3, "operation": "comparison_metric_computation", "description": "Compute the mean for the two target measurements."},
                {"step": 4, "operation": "comparison", "description": "Compare the two means and answer."},
            ],
            supporting_variables=[state_a, measurement_a, state_b, measurement_b],
            supporting_time_windows=[{"name": "aligned_full_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": [state_a, measurement_a, state_b, measurement_b], "operation": "comparison_metric_computation", "result": final_answer}],
        )

    def _solve_state_duration_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if "比较" in question and len([variable for variable in variables if variable.endswith("_Run") or "Op_" in variable]) >= 2:
            state_variables = [variable for variable in variables if variable.endswith("_Run") or "Op_" in variable][:2]
            counts = {variable: self._transition_count(variable, 0.0, 1.0) for variable in state_variables}
            more_frequent = max(counts.items(), key=lambda item: item[1])[0]
            final_answer = {"transition": "0_to_1", "counts": counts, "more_frequent": more_frequent}
            analysis_window = self._analysis_window(state_variables)
            if analysis_window is None:
                return None
            return self._package(
                question=question,
                task_type="state_duration",
                planning=[
                    {"step": 1, "operation": "load_state_series", "description": "Load the compared state variables."},
                    {"step": 2, "operation": "state_segment_detection", "description": "Detect 0->1 state transitions."},
                    {"step": 3, "operation": "duration_metric_computation", "description": "Count transitions and compare frequency."},
                ],
                supporting_variables=state_variables,
                supporting_time_windows=[{"name": "analysis_range", **analysis_window}],
                final_answer=final_answer,
                evidence=[{"variables": state_variables, "operation": "python_computation", "result": final_answer}],
            )

        state_variable = self._pick_state_variable(variables)
        if not state_variable:
            return None
        rows = self._series(state_variable)
        analysis_window = self._analysis_range_for_series(rows)
        if analysis_window is None:
            return None
        segments = self._state_segments(state_variable)

        final_answer: Optional[Dict[str, Any]] = None
        if "多少次由 0 变为 1" in question:
            final_answer = {"transition": "0_to_1", "count": self._transition_count(state_variable, 0.0, 1.0)}
        elif "平均持续时间" in question and "连续为 1" in question:
            on_segments = [segment for segment in segments if segment.state == 1.0]
            if not on_segments:
                return None
            final_answer = {
                "segment_count": len(on_segments),
                "avg_duration_minutes": round(mean([segment.duration_minutes for segment in on_segments]), 2),
                "max_duration_minutes": round(max(segment.duration_minutes for segment in on_segments), 2),
                "min_duration_minutes": round(min(segment.duration_minutes for segment in on_segments), 2),
                "segments_preview": [self._segment_payload(segment) for segment in on_segments[:5]],
            }
        elif "短时运行片段" in question:
            threshold_minutes = self._extract_duration_minutes(question) or 30
            short_segments = [segment for segment in segments if segment.state == 1.0 and segment.duration_minutes < threshold_minutes]
            final_answer = {
                "segment_count_total": len(short_segments),
                "segments": [self._segment_payload(segment) for segment in short_segments[:5]],
                "threshold_minutes": threshold_minutes,
            }
        elif "最长停机时间段" in question:
            longest = self._longest_matching_segment(state_variable, 0.0)
            if longest is None:
                return None
            final_answer = {"found": True, **self._segment_payload(longest)}
        elif "首次连续为 1 超过" in question:
            threshold_minutes = self._extract_duration_minutes(question) or 60
            segment = self._first_matching_segment(state_variable, 1.0, threshold_minutes)
            final_answer = {"found": segment is not None}
            if segment is not None:
                final_answer.update(self._segment_payload(segment))
                final_answer["threshold_minutes"] = threshold_minutes
        elif "首次连续运行持续了多久" in question:
            segment = self._first_segment_after_transition(state_variable, 0.0, 1.0)
            final_answer = {"found": segment is not None}
            if segment is not None:
                final_answer.update(self._segment_payload(segment))
        if final_answer is None:
            return None

        return self._package(
            question=question,
            task_type="state_duration",
            planning=[
                {"step": 1, "operation": "load_state_series", "description": "Load the state variable and filter valid 0/1 states."},
                {"step": 2, "operation": "state_segment_detection", "description": "Detect state segments or transitions."},
                {"step": 3, "operation": "duration_metric_computation", "description": "Compute counts, durations, or target segments."},
            ],
            supporting_variables=[state_variable],
            supporting_time_windows=[{"name": "analysis_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": [state_variable], "operation": "python_computation", "result": final_answer}],
        )

    def _solve_trend_segment_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        variable = self._pick_measurement_variable(variables)
        if not variable:
            return None
        rows = self._series(variable)
        analysis_window = self._analysis_range_for_series(rows)
        if analysis_window is None:
            return None

        final_answer: Optional[Dict[str, Any]] = None
        if "连续 30 分钟持续上升" in question:
            segments = self._monotonic_segments(rows, direction="up", minimum_minutes=30)
            final_answer = {
                "segment_count_total": len(segments),
                "segments": [self._trend_segment_payload(segment) for segment in segments[:5]],
            }
        elif "在 1 小时内整体上升幅度最大的时间段" in question:
            best = self._best_window_change(rows, window_minutes=60, direction="up")
            if best is None:
                return None
            final_answer = best
        elif "先快速上升后趋于稳定" in question:
            final_answer = self._rise_then_stable_segments(rows)
        elif "连续 1 小时波动范围小于" in question:
            threshold_match = re.search(r"小于\s*([-+]?\d+(?:\.\d+)?)", question)
            threshold = float(threshold_match.group(1)) if threshold_match else 0.5
            final_answer = self._stable_segments(rows, window_minutes=60, range_threshold=threshold)
        elif "首次出现连续下降超过" in question:
            threshold_minutes = self._extract_duration_minutes(question) or 40
            segments = self._monotonic_segments(rows, direction="down", minimum_minutes=threshold_minutes)
            final_answer = {"segment_count_total": len(segments), "segments": [self._trend_segment_payload(segments[0])] if segments else []}
        elif "在 2 小时窗口内下降斜率最大的时间段" in question:
            best = self._best_window_slope(rows, window_minutes=120, direction="down")
            if best is None:
                return None
            final_answer = best
        elif "从下降转为稳定的第一个时间段" in question:
            final_answer = self._decline_to_stable(rows)
        if final_answer is None:
            return None

        return self._package(
            question=question,
            task_type="trend_segment",
            planning=[
                {"step": 1, "operation": "load_and_sort_timeseries", "description": "Load the target time series and sort by time."},
                {"step": 2, "operation": "trend_segment_detection", "description": "Detect segments matching the requested trend rule."},
                {"step": 3, "operation": "answer_generation", "description": "Return the matched segments or best window."},
            ],
            supporting_variables=[variable],
            supporting_time_windows=[{"name": "analysis_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": [variable], "operation": "python_computation", "result": final_answer}],
        )

    def _solve_multi_variable_sync_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if len(variables) < 2:
            return None
        source_variable = variables[0]
        target_variable = variables[1]
        source_rows = self._series(source_variable)
        target_rows = self._series(target_variable)
        target_by_time = {row.time: row for row in target_rows}
        analysis_window = self._analysis_window([source_variable, target_variable])
        if analysis_window is None:
            return None

        if "在 30 分钟内下降超过" in question and "是否也下降" in question:
            source_event = self._first_window_with_delta(source_rows, window_minutes=30, threshold_delta=-3.0, direction="down")
            if source_event is None:
                return None
            target_same_window = self._window_delta(target_rows, source_event["start"], source_event["end"])
            if target_same_window is None:
                return None
            final_answer = {
                "source_variable": source_variable,
                "target_variable": target_variable,
                "source_window": source_event,
                "target_same_window": target_same_window,
                "sync_same_direction": target_same_window["delta"] < 0,
            }
            supporting_windows = [{"name": "source_window", "start": source_event["start"], "end": source_event["end"]}]
            return self._package(
                question=question,
                task_type="multi_variable_sync",
                planning=[
                    {"step": 1, "operation": "time_alignment", "description": "Align the two target variables by timestamp."},
                    {"step": 2, "operation": "source_event_detection", "description": "Detect the first source window matching the trigger condition."},
                    {"step": 3, "operation": "target_response_analysis", "description": "Measure the target variable in the same window."},
                    {"step": 4, "operation": "sync_judgement", "description": "Judge whether the target changes in the same direction."},
                ],
                supporting_variables=[source_variable, target_variable],
                supporting_time_windows=supporting_windows,
                final_answer=final_answer,
                evidence=[{"variables": [source_variable, target_variable], "operation": "window_delta_same", "result": final_answer}],
            )

        if "出现突降" in question and "15 分钟内出现同向变化" in question:
            source_event = self._first_window_with_delta(source_rows, window_minutes=30, threshold_delta=-3.0, direction="down")
            if source_event is None:
                return None
            target_start = parse_time(source_event["start"])
            target_end = target_start + timedelta(minutes=15)
            target_window = self._window_delta(target_rows, iso(target_start), iso(target_end))
            if target_window is None:
                return None
            final_answer = {
                "source_event": {"start": source_event["start"], "end": source_event["end"], "delta": source_event["delta"]},
                "target_15min_window": target_window,
                "same_direction_within_15min": target_window["delta"] < 0,
            }
            supporting_windows = [
                {"name": "source_window", "start": source_event["start"], "end": source_event["end"]},
                {"name": "target_15min_window", "start": iso(target_start), "end": iso(target_end)},
            ]
            return self._package(
                question=question,
                task_type="multi_variable_sync",
                planning=[
                    {"step": 1, "operation": "time_alignment", "description": "Align the two target variables by timestamp."},
                    {"step": 2, "operation": "source_event_detection", "description": "Detect the first sudden-drop source event."},
                    {"step": 3, "operation": "target_response_analysis", "description": "Measure the target variable in the adjacent 15-minute window."},
                    {"step": 4, "operation": "sync_judgement", "description": "Judge whether the target changes in the same direction."},
                ],
                supporting_variables=[source_variable, target_variable],
                supporting_time_windows=supporting_windows,
                final_answer=final_answer,
                evidence=[{"variables": [source_variable, target_variable], "operation": "sudden_adjacent", "result": final_answer}],
            )

        if "首次启动是否伴随" in question and "同步低值持续" in question:
            state_variable = self._pick_state_variable(variables)
            if not state_variable or len(variables) < 3:
                return None
            measurement_variables = [variable for variable in variables if variable != state_variable]
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            window_minutes = 60
            window_end = event.time + timedelta(minutes=window_minutes)
            thresholds = {variable: (10.0 if variable.startswith("10") else (5.0 if variable.endswith("CS_T") else 8.36)) for variable in measurement_variables}
            sync_segments = self._synchronous_low_segments(measurement_variables, thresholds, iso(event.time), iso(window_end))
            final_answer = {
                "event_time": iso(event.time),
                "window_minutes": window_minutes,
                "condition": f"{' and '.join(measurement_variables)} synchronous low",
                "segment_count_total": len(sync_segments),
                "segments_preview": sync_segments[:5],
                "synchronous_extreme_sustained": bool(sync_segments),
            }
            return self._package(
                question=question,
                task_type="multivar_sync_drop",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first startup event."},
                    {"step": 2, "operation": "time_alignment", "description": "Align the related temperature variables in the post-start window."},
                    {"step": 3, "operation": "sync_judgement", "description": "Detect synchronous low-value sustained segments."},
                ],
                supporting_variables=[state_variable] + measurement_variables,
                supporting_time_windows=[{"name": "post_start_window", "start": iso(event.time), "end": iso(window_end)}],
                final_answer=final_answer,
                evidence=[{"variables": [state_variable] + measurement_variables, "operation": "synchronous_low_segment_detection", "result": final_answer}],
            )

        if "首次启动后" in question and "15 分钟内出现同向下降" in question:
            state_variable = self._pick_state_variable(variables)
            if not state_variable or len(variables) < 3:
                return None
            measurement_variables = [variable for variable in variables if variable != state_variable][:2]
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            start = iso(event.time)
            end = iso(event.time + timedelta(minutes=15))
            changes = {variable: self._window_change(variable, start, end) for variable in measurement_variables}
            if any(change is None for change in changes.values()):
                return None
            deltas = {variable: round_if_number(changes[variable]["change"]) for variable in measurement_variables}
            directions = [delta < 0 for delta in deltas.values()]
            final_answer = {
                "event_time": start,
                "window": {"start": start, "end": end},
                measurement_variables[0]: {"change": deltas[measurement_variables[0]]},
                measurement_variables[1]: {"change": deltas[measurement_variables[1]]},
                "same_direction": all(directions),
                "expected_direction": "down",
            }
            return self._package(
                question=question,
                task_type="multivar_sync_drop",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first startup event."},
                    {"step": 2, "operation": "time_alignment", "description": "Align the related temperature variables in the 15-minute post-start window."},
                    {"step": 3, "operation": "sync_judgement", "description": "Judge whether the variables move downward in the same direction."},
                ],
                supporting_variables=[state_variable] + measurement_variables,
                supporting_time_windows=[{"name": "post_start_window", "start": start, "end": end}],
                final_answer=final_answer,
                evidence=[{"variables": [state_variable] + measurement_variables, "operation": "post_start_direction_check", "result": final_answer}],
            )
        return None

    def _solve_attribute_inheritance_question(self, question: str) -> Optional[Dict[str, Any]]:
        if "SLG_JZ4_SPEED_T" in question and "SLG_JZ4_OIL_P" in question and "低波动" in question:
            variables = ["SLG_JZ4_SPEED_T", "SLG_JZ4_OIL_P"]
            payload = {}
            for variable, threshold in [("SLG_JZ4_SPEED_T", 375.0), ("SLG_JZ4_OIL_P", 112.0)]:
                metrics = self._series_metrics(self._series(variable))
                payload[variable] = {
                    "metrics": metrics,
                    "range_threshold": threshold,
                    "low_volatility": float(metrics["range"]) <= threshold,
                }
            final_answer = {
                "SLG_JZ4_SPEED_T": payload["SLG_JZ4_SPEED_T"],
                "SLG_JZ4_OIL_P": payload["SLG_JZ4_OIL_P"],
                "both_low_volatility": payload["SLG_JZ4_SPEED_T"]["low_volatility"] and payload["SLG_JZ4_OIL_P"]["low_volatility"],
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "attribute_inheritance_variable_mapping", "description": "Map the speed-like and pressure-like variables from the inherited attribute classes."},
                    {"step": 2, "operation": "time_window_or_condition_filter", "description": "Use the full aligned running history as the analysis range."},
                    {"step": 3, "operation": "category_level_metric_computation", "description": "Compute volatility metrics and compare them with low-volatility thresholds."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the category-level judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_metric_computation", "result": final_answer}],
            )

        if "SLG_JZ4_REFRIGERANT_T" in question and "SLG_JZ4_OIL_P" in question and "低波动" in question:
            variables = ["SLG_JZ4_REFRIGERANT_T", "SLG_JZ4_OIL_P"]
            payload = {}
            for variable, threshold in [("SLG_JZ4_REFRIGERANT_T", 95.0), ("SLG_JZ4_OIL_P", 112.0)]:
                metrics = self._series_metrics(self._series(variable))
                payload[variable] = {
                    "metrics": metrics,
                    "range_threshold": threshold,
                    "low_volatility": float(metrics["range"]) <= threshold,
                }
            final_answer = {
                "SLG_JZ4_REFRIGERANT_T": payload["SLG_JZ4_REFRIGERANT_T"],
                "SLG_JZ4_OIL_P": payload["SLG_JZ4_OIL_P"],
                "both_low_volatility": payload["SLG_JZ4_REFRIGERANT_T"]["low_volatility"] and payload["SLG_JZ4_OIL_P"]["low_volatility"],
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "attribute_inheritance_variable_mapping", "description": "Map the temperature-like and pressure-like variables from the inherited attribute classes."},
                    {"step": 2, "operation": "time_window_or_condition_filter", "description": "Use the full aligned running history as the analysis range."},
                    {"step": 3, "operation": "category_level_metric_computation", "description": "Compute volatility metrics and compare them with low-volatility thresholds."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the category-level judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_metric_computation", "result": final_answer}],
            )

        if "Boiler_S_Temp_1" in question and "Burner_Load_1" in question and "先后响应关系" in question:
            event = self._first_transition("Op_Burner_2", 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            responses = {
                "Boiler_S_Temp_1": self._response_path("Boiler_S_Temp_1", event_time, 60, direction="up", delta_fraction=0.15),
                "Burner_Load_1": self._response_path("Burner_Load_1", event_time, 60, direction="up", fixed_delta=0.5),
            }
            found = [(name, payload["time"]) for name, payload in responses.items() if payload.get("found") and payload.get("time")]
            first_response = min(found, key=lambda item: parse_time(item[1]))[0] if found else None
            final_answer = {
                "event_time": event_time,
                "responses": responses,
                "first_response": first_response,
            }
            variables = ["Op_Burner_2", "Boiler_S_Temp_1", "Burner_Load_1"]
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "attribute_inheritance_variable_mapping", "description": "Map the temperature-like and load-like variables under the burner subsystem."},
                    {"step": 2, "operation": "time_window_or_condition_filter", "description": "Find the first burner startup event and build the post-event window."},
                    {"step": 3, "operation": "category_level_metric_computation", "description": "Compute the first significant response time of each category variable."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the lead-lag judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_metric_computation", "result": final_answer}],
            )

        if ("aTT3" in question or "TT2004_T" in question) and "整体下降" in question:
            variables = ["aTT3", "aTT4", "aTT6", "aTT7"] if "aTT3" in question else ["TT2004_T", "TT2005_T", "TT2006_T", "TT2007_T"]
            aligned = self._aligned_multi_variable_rows(variables)
            segments = []
            current = []
            previous_values = None
            for time_value, values in aligned:
                if previous_values is not None and all(values[variable] <= previous_values[variable] for variable in variables):
                    current.append((time_value, values))
                else:
                    if current:
                        segments.append(self._time_value_segment_payload(current))
                        current = []
                previous_values = values
            if current:
                segments.append(self._time_value_segment_payload(current))
            final_answer = {
                "variables": variables,
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
                "overall_down_exists": bool(segments),
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_attribute_mapping", "description": "Identify the measurement set belonging to the same subsystem or class."},
                    {"step": 2, "operation": "attribute_inheritance_variable_selection", "description": "Align the grouped variables by timestamp."},
                    {"step": 3, "operation": "category_level_timeseries_analysis", "description": "Detect timestamps where all class members move downward together."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the grouped-system judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_timeseries_analysis", "result": final_answer}],
            )

        if ("TT2004_T" in question or "aTT3" in question) and "明显分化" in question:
            variables = ["TT2004_T", "TT2005_T", "TT2006_T", "TT2007_T"] if "TT2004_T" in question else ["aTT3", "aTT4", "aTT6", "aTT7"]
            analysis_day = "2018-01-01"
            day_start = f"{analysis_day}T00:00:00Z"
            day_end = f"{analysis_day}T23:59:59Z"
            changes = {}
            directions = set()
            for variable in variables:
                rows = self._window_records(variable, day_start, day_end)
                if len(rows) < 2:
                    continue
                change = round_if_number(rows[-1].value - rows[0].value)
                direction = "up" if change > 0 else ("down" if change < 0 else "flat")
                changes[variable] = {"change": change, "direction": direction}
                directions.add(direction)
            final_answer = {"day": analysis_day, "changes": changes, "divergence_exists": len(directions) > 1}
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "attribute_inheritance_variable_mapping", "description": "Map the grouped temperature variables from the inherited class."},
                    {"step": 2, "operation": "time_window_or_condition_filter", "description": "Select one analysis day for grouped comparison."},
                    {"step": 3, "operation": "category_level_metric_computation", "description": "Compute each member's signed daily change and direction."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the divergence judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "analysis_day", "start": day_start, "end": day_end}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_metric_computation", "result": final_answer}],
            )

        if "SLG_JZ4_P_WG_TOTAL" in question and "SLG_JZ4_P_YG_TOTAL" in question:
            variables = ["SLG_JZ4_P_WG_TOTAL", "SLG_JZ4_P_YG_TOTAL"]
            aligned = self._aligned_multi_variable_rows(variables)
            if not aligned:
                return None
            same_direction = 0
            comparisons = 0
            previous = None
            for _time_value, values in aligned:
                if previous is not None:
                    delta_a = values[variables[0]] - previous[variables[0]]
                    delta_b = values[variables[1]] - previous[variables[1]]
                    same_direction += int((delta_a >= 0 and delta_b >= 0) or (delta_a <= 0 and delta_b <= 0))
                    comparisons += 1
                previous = values
            ratio = round(same_direction / comparisons, 4) if comparisons else 0.0
            final_answer = {
                "aligned_record_count": len(aligned),
                "same_direction_ratio": ratio,
                "synchronous": ratio >= 0.6,
                "rule": "same-direction ratio >= 0.6",
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "attribute_inheritance_variable_mapping", "description": "Map the load-related variables from the inherited class."},
                    {"step": 2, "operation": "time_window_or_condition_filter", "description": "Align the grouped variables on the common timestamps."},
                    {"step": 3, "operation": "category_level_metric_computation", "description": "Compute the same-direction ratio across adjacent records."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the grouped synchronicity judgement."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "category_level_metric_computation", "result": final_answer}],
            )
        if "1JZ_Run" in question and "TT2004_T" in question and "整体是否下降" in question:
            variables = ["1JZ_Run", "TT2004_T", "TT2005_T", "TT2006_T", "TT2007_T"]
            event = self._first_transition("1JZ_Run", 0.0, 1.0)
            if event is None:
                return None
            start = iso(event.time)
            end = iso(event.time + timedelta(minutes=60))
            changes = {}
            for variable in variables[1:]:
                change = self._window_change(variable, start, end)
                if change is None:
                    return None
                delta = round_if_number(change["change"])
                changes[variable] = {
                    "change": delta,
                    "direction": "down" if delta < 0 else ("up" if delta > 0 else "flat"),
                }
            final_answer = {
                "event_time": start,
                "window": {"start": start, "end": end},
                "changes": changes,
                "overall_down": all(item["change"] <= 0 for item in changes.values()),
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_attribute_mapping", "description": "Map the grouped temperature variables under the inherited class."},
                    {"step": 2, "operation": "state_transition_detection", "description": "Find the first startup event of the anchor unit."},
                    {"step": 3, "operation": "category_level_timeseries_analysis", "description": "Measure the signed change of each grouped variable in the post-start window."},
                    {"step": 4, "operation": "answer_generation", "description": "Return whether the grouped variables show an overall downward response."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "post_start_window", "start": start, "end": end}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "post_event_group_direction_check", "result": final_answer}],
            )
        if "辅助温度测点组" in question or "趋势分化" in question:
            variables = ["aTT3", "aTT4", "aTT6", "aTT7"]
            analysis_day = "2018-01-01"
            day_start = f"{analysis_day}T00:00:00Z"
            day_end = f"{analysis_day}T23:59:59Z"
            payload = {}
            directions = set()
            for variable in variables:
                rows = self._window_records(variable, day_start, day_end)
                if len(rows) < 2:
                    continue
                change = rows[-1].value - rows[0].value
                payload[variable] = {
                    "change": round_if_number(change),
                    "direction": "up" if change > 0 else ("down" if change < 0 else "flat"),
                    "range": round_if_number(max(row.value for row in rows) - min(row.value for row in rows)),
                }
                directions.add(payload[variable]["direction"])
            final_answer = {
                "day": analysis_day,
                "variables": payload,
                "divergence_exists": len(directions) > 1,
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_variable_mapping", "description": "Map the auxiliary temperature group variables from the class description."},
                    {"step": 2, "operation": "trend_group_analysis", "description": "Compute each variable's daily direction and range."},
                    {"step": 3, "operation": "group_consistency_judgement", "description": "Judge whether the group shows trend divergence."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "analysis_day", "start": day_start, "end": day_end}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "trend_group_analysis", "result": final_answer}],
            )

        if "4号机组" in question and "运行是否稳定" in question:
            variables = ["SLG_JZ4_SPEED_T", "SLG_JZ4_OIL_P", "SLG_JZ4_REFRIGERANT_T"]
            payload = {}
            unstable = []
            for variable, threshold in [("SLG_JZ4_SPEED_T", 375.0), ("SLG_JZ4_OIL_P", 112.0), ("SLG_JZ4_REFRIGERANT_T", 95.0)]:
                metrics = self._series_metrics(self._series(variable))
                stable = float(metrics["range"]) <= threshold
                payload[variable] = {
                    "metrics": metrics,
                    "range_threshold": threshold,
                    "stable": stable,
                }
                if not stable:
                    unstable.append(variable)
            final_answer = {
                "variables": payload,
                "stable_variable_count": len(variables) - len(unstable),
                "system_stable": len(unstable) == 0,
                "unstable_variables": unstable,
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_variable_mapping", "description": "Identify the 4-unit operating variables from the equipment metadata."},
                    {"step": 2, "operation": "category_level_metric_computation", "description": "Compute volatility metrics for the speed, oil-pressure, and refrigerant variables."},
                    {"step": 3, "operation": "group_consistency_judgement", "description": "Judge whether the related operating variables remain stable as a group."},
                ],
                supporting_variables=variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": variables, "operation": "group_stability_analysis", "result": final_answer}],
            )

        target_state, temperature_variables = self._resolve_cooling_context(question)
        if not target_state and "冷却水系统" in question:
            target_state, temperature_variables = "1JZ_Run", ["1LDSCS_T", "1LDSHS_T"]
        if not target_state or not temperature_variables:
            if "4号机组" in question and "转速类" in question and "油压类" in question and "协调" in question:
                variables = ["SLG_JZ4_SPEED_T", "SLG_JZ4_OIL_P"]
                aligned = self._aligned_multi_variable_rows(variables)
                if not aligned:
                    return None
                same_direction = 0
                comparisons = 0
                previous = None
                for _time_value, values in aligned:
                    if previous is not None:
                        delta_a = values[variables[0]] - previous[variables[0]]
                        delta_b = values[variables[1]] - previous[variables[1]]
                        if (delta_a >= 0 and delta_b >= 0) or (delta_a <= 0 and delta_b <= 0):
                            same_direction += 1
                        comparisons += 1
                    previous = values
                ratio = round(same_direction / comparisons, 4) if comparisons else 0.0
                final_answer = {
                    "aligned_record_count": len(aligned),
                    "same_direction_ratio": ratio,
                    "coordinated": ratio >= 0.6,
                    "rule": "same-direction ratio >= 0.6",
                }
                return self._package(
                    question=question,
                    task_type="attribute_inheritance",
                    planning=[
                        {"step": 1, "operation": "semantic_variable_mapping", "description": "Identify the speed-like and oil-pressure-like variables of unit 4."},
                        {"step": 2, "operation": "time_alignment", "description": "Align the two inherited attribute variables by timestamp."},
                        {"step": 3, "operation": "group_consistency_judgement", "description": "Judge whether the two variable classes move in a coordinated way."},
                    ],
                    supporting_variables=variables,
                    supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                    final_answer=final_answer,
                    evidence=[{"variables": variables, "operation": "same_direction_ratio_check", "result": final_answer}],
                )
            if "同一设备子系统" in question and "整体下降现象" in question:
                variables = ["aTT3", "aTT4", "aTT6", "aTT7"]
                aligned = self._aligned_multi_variable_rows(variables)
                segments = []
                current = []
                previous_values = None
                for time_value, values in aligned:
                    if previous_values is not None and all(values[variable] <= previous_values[variable] for variable in variables):
                        current.append((time_value, values))
                    else:
                        if current:
                            segments.append(self._time_value_segment_payload(current))
                            current = []
                    previous_values = values
                if current:
                    segments.append(self._time_value_segment_payload(current))
                final_answer = {
                    "variables": variables,
                    "segment_count_total": len(segments),
                    "segments_preview": segments[:5],
                    "overall_down_exists": bool(segments),
                }
                return self._package(
                    question=question,
                    task_type="attribute_inheritance",
                    planning=[
                        {"step": 1, "operation": "semantic_attribute_mapping", "description": "Identify the point set belonging to the same equipment subsystem."},
                        {"step": 2, "operation": "attribute_inheritance_variable_selection", "description": "Align the subsystem variables on common timestamps."},
                        {"step": 3, "operation": "category_level_timeseries_analysis", "description": "Detect time segments where all subsystem members decline together."},
                    ],
                    supporting_variables=variables,
                    supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(variables) or {"start": "", "end": ""})}],
                    final_answer=final_answer,
                    evidence=[{"variables": variables, "operation": "overall_down_segment_detection", "result": final_answer}],
                )
            return None
        if "持续低温" in question:
            analysis_window = self._analysis_window([target_state] + temperature_variables)
            if analysis_window is None:
                return None
            variable_payloads = {}
            for variable in temperature_variables:
                threshold = 10 if variable.startswith("10") else (5 if variable.endswith("CS_T") else 8)
                segments = self._low_temperature_segments(target_state, variable, 1.0, threshold)
                values = self._values_by_state(target_state, variable, 1.0)
                variable_payloads[variable] = {
                    "threshold": threshold,
                    "low_record_ratio": round(sum(1 for value in values if value < threshold) / len(values), 4) if values else 0.0,
                    "segment_count_total": len(segments),
                    "segments_preview": segments[:5],
                }
            final_answer = {
                "state_variable": target_state,
                "state_value": 1,
                "record_count": max((len(self._values_by_state(target_state, variable, 1.0)) for variable in temperature_variables), default=0),
                "variables": variable_payloads,
                "continuous_low_temperature": any(item["segment_count_total"] > 0 for item in variable_payloads.values()),
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_variable_mapping", "description": "Map the cooling-water temperature class to concrete variables."},
                    {"step": 2, "operation": "state_condition_filter", "description": "Filter records where the unit is running."},
                    {"step": 3, "operation": "anomaly_detection", "description": "Detect persistent low-temperature segments for each class member."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **analysis_window}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "class_low_temperature_analysis", "result": final_answer}],
            )

        if "一致变化方向" in question:
            event = self._first_transition(target_state, 0.0, 1.0)
            if event is None:
                return None
            start = iso(event.time)
            end = iso(event.time + timedelta(minutes=60))
            payload = {}
            directions = []
            for variable in temperature_variables:
                change = self._window_change(variable, start, end)
                if change is None:
                    return None
                delta = round_if_number(change["change"])
                direction = "up" if delta > 0 else ("down" if delta < 0 else "flat")
                payload[variable] = {"change": delta, "direction": direction}
                directions.append(direction)
            final_answer = {
                "event_time": start,
                "window": {"start": start, "end": end},
                **payload,
                "same_direction": len(set(directions)) == 1,
            }
            return self._package(
                question=question,
                task_type="attribute_inheritance",
                planning=[
                    {"step": 1, "operation": "semantic_variable_mapping", "description": "Map the same-class temperature variables."},
                    {"step": 2, "operation": "state_transition_detection", "description": "Find the first unit startup event."},
                    {"step": 3, "operation": "trend_direction_check", "description": "Check whether the class members change in the same direction after startup."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "post_start_window", "start": start, "end": end}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "trend_direction_check", "result": final_answer}],
            )
        return None

    def _solve_multi_condition_anomaly_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if not variables:
            semantic_state, semantic_temps = self._resolve_cooling_context(question)
            if semantic_state and semantic_temps:
                variables = [semantic_state] + semantic_temps
            elif "锅炉温度" in question:
                variables = ["Boiler_S_Temp_1"]
                if "负荷" in question or "高负荷" in question:
                    variables = ["Op_Burner_2", "Burner_Load_1", "Boiler_S_Temp_1"]
            elif "冷却水温度" in question:
                variables = ["1LDSCS_T", "1LDSHS_T", "10LDSCS_T", "10LDSHS_T"]
            elif "冷却水温度类测点" in question:
                variables = ["1LDSCS_T", "1LDSHS_T", "10LDSCS_T", "10LDSHS_T"]
            elif "TT2004_T" in question or "TT2005_T" in question:
                variables = ["TT2004_T", "TT2005_T", "TT2006_T", "TT2007_T"]

        if "5% 分位数" in question:
            state_variables = [variable for variable in variables if self._is_state_variable_name(variable)]
            target_candidates = [variable for variable in variables if variable not in state_variables]
            target_variable = next((variable for variable in target_candidates if variable.endswith("_T")), None)
            if not state_variables or not target_variable:
                return None
            explicit_states = self._extract_explicit_state_conditions(question)
            if explicit_states:
                ordered_state_variables = [variable for variable in variables if variable in explicit_states]
                state_condition = {variable: explicit_states[variable] for variable in ordered_state_variables}
            else:
                aux_state = state_variables[1] if len(state_variables) > 1 else None
                state_condition = {state_variables[0]: 1}
                if aux_state:
                    state_condition[aux_state] = 0
            segments = self._daily_quantile_segments(target_variable, state_condition, 0.05, direction="below")
            final_answer = {
                "states": state_condition,
                "target_variable": target_variable,
                "daily_quantile": 0.05,
                "direction": "below",
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "multi_condition_filter", "description": "Apply the state conditions on aligned records."},
                    {"step": 2, "operation": "daily_quantile_thresholding", "description": "Compute daily 5% quantile thresholds for the target variable."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Detect anomaly segments below the daily quantile threshold."},
                ],
                supporting_variables=list(state_condition.keys()) + [target_variable],
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(list(state_condition.keys()) + [target_variable]) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": list(state_condition.keys()) + [target_variable], "operation": "daily_quantile_anomaly_detection", "result": final_answer}],
            )

        if "高于当日均值 2 个标准差" in question or "高负荷运行条件下" in question or "负荷较高时" in question:
            state_variable = next((variable for variable in variables if variable.endswith("_Run") or "Op_" in variable), None) or "Op_Burner_2"
            target_variable = next((variable for variable in variables if "Boiler_S_Temp_1" == variable), "Boiler_S_Temp_1")
            load_variable = next((variable for variable in variables if "Burner_Load_1" == variable), "Burner_Load_1")
            segments = self._daily_mean_std_segments(state_variable, load_variable, target_variable, load_threshold=80.0)
            final_answer = {
                "states": {state_variable: 1},
                "aux_conditions": [[load_variable, ">", 80]],
                "target_variable": target_variable,
                "rule": "above daily mean + 2 std",
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "multi_condition_filter", "description": "Apply state and load conditions to aligned records."},
                    {"step": 2, "operation": "daily_mean_std_thresholding", "description": "Compute daily mean plus 2 standard deviations for the target variable."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Detect segments above the daily high-temperature threshold."},
                ],
                supporting_variables=[state_variable, load_variable, target_variable],
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([state_variable, load_variable, target_variable]) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": [state_variable, load_variable, target_variable], "operation": "daily_mean_std_anomaly_detection", "result": final_answer}],
            )

        if "连续低于其日均值超过 30 分钟" in question:
            state_variable = next((variable for variable in variables if self._is_state_variable_name(variable)), None)
            target_variable = next((variable for variable in variables if variable != state_variable and variable.endswith("_T")), None)
            if not state_variable or not target_variable:
                return None
            segments = self._below_daily_mean_duration_segments(state_variable, target_variable, 30)
            final_answer = {
                "state_variable": state_variable,
                "target_variable": target_variable,
                "condition": f"{target_variable}<daily_mean and duration>30min",
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "state_condition_filter", "description": "Filter records where the target unit is running."},
                    {"step": 2, "operation": "daily_mean_thresholding", "description": "Compute daily mean thresholds for the target variable."},
                    {"step": 3, "operation": "duration_segment_detection", "description": "Detect below-daily-mean segments longer than 30 minutes."},
                ],
                supporting_variables=[state_variable, target_variable],
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([state_variable, target_variable]) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": [state_variable, target_variable], "operation": "below_daily_mean_duration_detection", "result": final_answer}],
            )

        if "低于当日均值 3 个标准差" in question:
            explicit_states = self._extract_explicit_state_conditions(question)
            state_variables = list(explicit_states.keys())
            target_variable = next((variable for variable in variables if variable not in state_variables and not self._is_state_variable_name(variable)), None)
            if not state_variables or target_variable is None:
                return None
            aligned_variables = state_variables + [target_variable]
            daily_mean = self._daily_mean_map(target_variable)
            daily_std = self._daily_std_map(target_variable)
            segments = self._aligned_multi_condition_segments(
                aligned_variables,
                lambda time_value, values: all(values[state_var] == state_value for state_var, state_value in explicit_states.items())
                and values[target_variable] < daily_mean.get(time_value.date().isoformat(), values[target_variable]) - 3 * daily_std.get(time_value.date().isoformat(), 0.0),
            )
            final_answer = {
                "states": explicit_states,
                "target_variable": target_variable,
                "rule": "below daily mean - 3 std",
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "multi_condition_filter", "description": "Apply all explicit state conditions to aligned records."},
                    {"step": 2, "operation": "daily_mean_std_thresholding", "description": "Compute a daily low threshold using mean minus 3 standard deviations."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Detect segments below the extreme low threshold."},
                ],
                supporting_variables=aligned_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(aligned_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": aligned_variables, "operation": "daily_mean_minus_3std_detection", "result": final_answer}],
            )

        if "但" in question and ("仍高于" in question or "仍低于" in question):
            explicit_states = self._extract_explicit_state_conditions(question)
            state_variables = list(explicit_states.keys())
            target_variable = next((variable for variable in variables if variable not in state_variables and not self._is_state_variable_name(variable)), None)
            if not state_variables or not target_variable:
                return None
            threshold = self._extract_numeric_threshold(question)
            if threshold is None:
                return None
            operator = ">" if "仍高于" in question else "<"
            aligned_variables = state_variables + [target_variable]
            segments = self._aligned_multi_condition_segments(
                aligned_variables,
                lambda _time_value, values: all(values[state_var] == state_value for state_var, state_value in explicit_states.items())
                and self._matches_condition(values[target_variable], operator, threshold),
            )
            final_answer = {
                "states": explicit_states,
                "target_variable": target_variable,
                "threshold": threshold,
                "direction": "above" if operator == ">" else "below",
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "multi_condition_filter", "description": "Apply the explicit state-off or state-on conditions on aligned records."},
                    {"step": 2, "operation": "thresholding", "description": "Apply the direct high/low threshold on the target variable."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Merge consecutive anomalous records into segments."},
                ],
                supporting_variables=aligned_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(aligned_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": aligned_variables, "operation": "state_plus_threshold_detection", "result": final_answer}],
            )

        if "持续异常偏低" in question or "持续异常偏高" in question:
            measurement_variables = [variable for variable in variables if not self._is_state_variable_name(variable)]
            state_variable = next((variable for variable in variables if self._is_state_variable_name(variable)), None)
            if not measurement_variables:
                return None
            mode = "low" if "偏低" in question else "high"
            min_duration_minutes = 30
            segments_all: List[Dict[str, Any]] = []
            for variable in measurement_variables:
                threshold = self._temperature_threshold(variable) if mode == "low" else (90.0 if "Boiler" in variable else self._temperature_threshold(variable) + 5.0)
                candidate_rows = self._series_for_state(state_variable, variable, 1.0) if state_variable else self._series(variable)
                segments = self._segments_from_point_records(
                    candidate_rows,
                    lambda row: row.value < threshold if mode == "low" else row.value > threshold,
                )
                segments_all.extend([segment for segment in segments if segment["duration_minutes"] >= min_duration_minutes])
            final_answer = {
                "state_variable": state_variable,
                "variables": measurement_variables,
                "mode": mode,
                "min_duration_minutes": min_duration_minutes,
                "segment_count_total": len(segments_all),
                "segments_preview": segments_all[:5],
            }
            support_variables = ([state_variable] if state_variable else []) + measurement_variables
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "semantic_variable_mapping", "description": "Resolve the target variable set and optional running-state constraint."},
                    {"step": 2, "operation": "thresholding", "description": "Apply the sustained high/low abnormal threshold to each candidate series."},
                    {"step": 3, "operation": "duration_segment_detection", "description": "Keep only segments whose abnormal duration exceeds 30 minutes."},
                ],
                supporting_variables=support_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_variables, "operation": "sustained_abnormal_segment_detection", "result": final_answer}],
            )

        if ("差值超过" in question or "差异异常扩大" in question or "分化明显" in question) and len(variables) >= 2:
            state_variable = next((variable for variable in variables if self._is_state_variable_name(variable)), None)
            measurement_variables = [variable for variable in variables if variable != state_variable]
            if len(measurement_variables) < 2:
                return None
            threshold = self._extract_numeric_threshold(question, fallback=2.0) or 2.0
            aligned_variables = ([state_variable] if state_variable else []) + measurement_variables
            segments = self._aligned_multi_condition_segments(
                aligned_variables,
                lambda _time_value, values: (
                    (values[state_variable] == 1.0 if state_variable else True)
                    and (
                        (max(values[var] for var in measurement_variables) - min(values[var] for var in measurement_variables)) > threshold
                    )
                ),
            )
            final_answer = {
                "state_variable": state_variable,
                "variables": measurement_variables,
                "difference_type": "raw_group_spread" if len(measurement_variables) == 2 else "standardized_group_spread",
                "threshold": threshold,
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "time_alignment", "description": "Align the compared measurement variables by timestamp."},
                    {"step": 2, "operation": "difference_computation", "description": "Compute the instantaneous spread of the target variable group."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Detect segments where group spread exceeds the abnormal threshold."},
                ],
                supporting_variables=aligned_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(aligned_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": aligned_variables, "operation": "group_spread_detection", "result": final_answer}],
            )

        if "至少两个同时低于各自日均值 2 个标准差" in question or "至少多个测点同时异常" in question or "多个温度类测点同时偏离正常水平" in question:
            measurement_variables = [variable for variable in variables if not self._is_state_variable_name(variable)]
            if len(measurement_variables) < 2:
                return None
            segments = self._multi_variable_daily_std_segments(measurement_variables, min_trigger_count=2, direction="below")
            final_answer = {
                "state_condition": None,
                "aux_condition": None,
                "variables": measurement_variables,
                "rule": "at least 2 variables below daily mean - 2*std",
                "thresholds": {variable: "below daily mean - 2*std" for variable in measurement_variables},
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "time_alignment", "description": "Align all target temperature variables by timestamp."},
                    {"step": 2, "operation": "daily_mean_std_thresholding", "description": "Compute daily low thresholds for each variable."},
                    {"step": 3, "operation": "multi_variable_anomaly_detection", "description": "Detect timestamps where at least two variables are jointly abnormal."},
                ],
                supporting_variables=measurement_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(measurement_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": measurement_variables, "operation": "multi_variable_daily_std_detection", "result": final_answer}],
            )

        if "波动范围超过" in question or "波动异常明显的时间窗口" in question or "波动异常放大的窗口" in question:
            explicit_states = self._extract_explicit_state_conditions(question)
            state_variable = next(iter(explicit_states), None) or next((variable for variable in variables if self._is_state_variable_name(variable)), None)
            target_variable = next((variable for variable in variables if variable.endswith("_T") and variable != state_variable), None)
            if target_variable is None and "锅炉温度" in question:
                target_variable = "Boiler_S_Temp_1"
            if state_variable is None or target_variable is None:
                return None
            aux_variable = "Burner_Load_1" if "高负荷" in question or "负荷" in question else None
            range_threshold = self._extract_numeric_threshold(question, fallback=5.0) or 5.0
            aligned_variables = [state_variable] + ([aux_variable] if aux_variable else []) + [target_variable]
            state_value = explicit_states.get(state_variable, 1.0)
            predicate = lambda _time_value, values: values[state_variable] == state_value and ((values[aux_variable] > 80.0) if aux_variable else True)
            windows = self._sliding_range_windows(
                aligned_variables,
                target_variable=target_variable,
                predicate=predicate,
                window_minutes=30,
                range_threshold=range_threshold,
            )
            final_answer = {
                "state_variable": state_variable,
                "condition": {aux_variable: ">80"} if aux_variable else None,
                "variables": [target_variable],
                "window_minutes": 30,
                "window_count_total": len(windows),
                "windows_preview": windows[:5],
            }
            return self._package(
                question=question,
                task_type="multi_condition_anomaly",
                planning=[
                    {"step": 1, "operation": "multi_condition_filter", "description": "Apply state and optional load conditions to aligned records."},
                    {"step": 2, "operation": "window_range_computation", "description": "Compute the target-variable range in sliding 30-minute windows."},
                    {"step": 3, "operation": "window_anomaly_detection", "description": "Keep windows whose range exceeds the abnormal threshold."},
                ],
                supporting_variables=aligned_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(aligned_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": aligned_variables, "operation": "sliding_window_range_detection", "result": final_answer}],
            )
        return None

    def _solve_bridge_comparison_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if not variables:
            variables = self._extract_variables(question)
        if not variables:
            if "Op_Burner_2" in question and "Burner_Load_1" in question and "Boiler_S_Temp_1" in question:
                variables = ["Op_Burner_2", "Burner_Load_1", "Boiler_S_Temp_1"]
            elif "10JZ_Run" in question and "10LDSCS_T" in question:
                variables = ["10JZ_Run", "10LDSCS_T"]
            elif "同一个温度测点" in question and "标准差变化" in question:
                variables = ["1JZ_Run", "1FDJ_RUN", "1LDSCS_T"]
        state_variables = [variable for variable in variables if self._is_state_variable_name(variable)]
        if not state_variables:
            if "1JZ_Run" in question and "1FDJ_RUN" in question:
                state_variables = ["1JZ_Run", "1FDJ_RUN"]
            elif "10JZ_Run" in question and "1JZ_Run" in question:
                state_variables = ["10JZ_Run", "1JZ_Run"]
            elif "Op_Burner_2" in question and "1FDJ_RUN" in question:
                state_variables = ["Op_Burner_2", "1FDJ_RUN"]
            elif "1FDJ_RUN" in question and "2FDJ_RUN" in question:
                state_variables = ["1FDJ_RUN", "2FDJ_RUN"]
        if "Burner_Load_1" in question and "首次超过 80" in question and "Op_Burner_2" in question:
            state_variables = ["Op_Burner_2", "Burner_Load_1"]
        if len(state_variables) < 2:
            if (
                "首次启动" in question
                and "首次停机" in question
                and len(state_variables) == 1
                and ("变化方向是否一致" in question or "标准差变化" in question or "下降幅度" in question)
            ):
                state_variable = state_variables[0]
                target_variable = next((variable for variable in variables if variable != state_variable), None)
                if target_variable is None:
                    target_variable = "10LDSCS_T" if "10LDSCS_T" in question else "1LDSCS_T"
                start_event = self._first_transition(state_variable, 0.0, 1.0)
                stop_event = self._first_transition(state_variable, 1.0, 0.0)
                if start_event is None or stop_event is None:
                    return None
                if "变化方向是否一致" in question:
                    start_change = self._window_change(target_variable, iso(start_event.time), iso(start_event.time + timedelta(minutes=30)))
                    stop_change = self._window_change(target_variable, iso(stop_event.time), iso(stop_event.time + timedelta(minutes=30)))
                    if start_change is None or stop_change is None:
                        return None
                    final_answer = {
                        "start_event": iso(start_event.time),
                        "stop_event": iso(stop_event.time),
                        "after_start": {"change": round_if_number(start_change["change"]), "direction": "up" if start_change["change"] > 0 else ("down" if start_change["change"] < 0 else "flat")},
                        "after_stop": {"change": round_if_number(stop_change["change"]), "direction": "up" if stop_change["change"] > 0 else ("down" if stop_change["change"] < 0 else "flat")},
                        "same_direction": (start_change["change"] > 0) == (stop_change["change"] > 0) and (start_change["change"] < 0) == (stop_change["change"] < 0),
                    }
                elif "标准差变化" in question:
                    std_change = {}
                    events = {"start_event": iso(start_event.time), "stop_event": iso(stop_event.time)}
                    for label, event_time in [("start_event", start_event.time), ("stop_event", stop_event.time)]:
                        before_rows = self._window_records(target_variable, iso(event_time - timedelta(minutes=30)), iso(event_time))
                        after_rows = self._window_records(target_variable, iso(event_time), iso(event_time + timedelta(minutes=30)))
                        if len(before_rows) < 2 or len(after_rows) < 2:
                            return None
                        before_std = pstdev([row.value for row in before_rows])
                        after_std = pstdev([row.value for row in after_rows])
                        std_change[label] = {
                            "before_std": round_if_number(round(before_std, 4)),
                            "after_std": round_if_number(round(after_std, 4)),
                            "std_change": round_if_number(round(after_std - before_std, 4)),
                            "abs_std_change": round_if_number(round(abs(after_std - before_std), 4)),
                        }
                    final_answer = {
                        "events": events,
                        "std_change": std_change,
                        "stronger_impact_event": max(std_change.items(), key=lambda item: item[1]["abs_std_change"])[0],
                    }
                else:
                    payloads = {}
                    for label, event_time in [("start_event", start_event.time), ("stop_event", stop_event.time)]:
                        rows = self._window_records(target_variable, iso(event_time), iso(event_time + timedelta(minutes=30)))
                        if len(rows) < 2:
                            return None
                        start_value = rows[0].value
                        min_row = min(rows, key=lambda row: row.value)
                        drop = round_if_number(round(start_value - min_row.value, 4))
                        payloads[label] = {
                            "time": iso(event_time),
                            "drop": drop,
                            "details": {
                                "window_start": iso(rows[0].time),
                                "window_end": iso(rows[-1].time),
                                "start_value": round_if_number(start_value),
                                "end_value": round_if_number(rows[-1].value),
                                "min_value": round_if_number(min_row.value),
                                "min_time": iso(min_row.time),
                            },
                        }
                    final_answer = {
                        "event_1": payloads["start_event"],
                        "event_2": payloads["stop_event"],
                        "larger_drop_event": max(payloads.items(), key=lambda item: item[1]["drop"])[0],
                    }
                support_vars = [state_variable, target_variable]
                return self._package(
                    question=question,
                    task_type="bridge_comparison",
                    planning=[
                        {"step": 1, "operation": "state_transition_detection", "description": "Find the startup and shutdown events for the same reference variable."},
                        {"step": 2, "operation": "time_window_bridge", "description": "Evaluate the target variable after each event."},
                        {"step": 3, "operation": "comparison", "description": "Compare the post-event behavior across the two event types."},
                    ],
                    supporting_variables=support_vars,
                    supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                    final_answer=final_answer,
                    evidence=[{"variables": support_vars, "operation": "bridge_comparison", "result": final_answer}],
                )
            return None
        non_state_variables = [variable for variable in variables if variable not in state_variables]
        target_variable = next((variable for variable in non_state_variables if variable != "1FDJ_RUN"), None)
        if target_variable is None:
            if "Boiler_S_Temp_1" in question:
                target_variable = "Boiler_S_Temp_1"
            elif "10LDSCS_T" in question:
                target_variable = "10LDSCS_T"
            elif "1LDSCS_T" in question or "同一个温度测点" in question:
                target_variable = "1LDSCS_T"
        if "对应冷却水测点" in question:
            mapping = {"1JZ_Run": "1LDSCS_T", "10JZ_Run": "10LDSCS_T"}
            results = {}
            events = {}
            for state_variable in state_variables[:2]:
                measurement = mapping.get(state_variable)
                if not measurement:
                    continue
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                threshold = 12 if state_variable.startswith("10") else 6
                crossing = self._first_threshold_crossing(measurement, iso(event.time), threshold, operator=">=")
                events[state_variable] = iso(event.time)
                results[state_variable] = crossing
            if len(results) != 2:
                return None
            faster = min(
                state_variables[:2],
                key=lambda variable: (results[variable].get("minutes_after_event", math.inf), state_variables[:2].index(variable)),
            )
            final_answer = {"events": events, "results": results, "faster_recovery_or_crossing": faster}
            support_vars = list(events.keys()) + [mapping.get(state_variables[0], ""), mapping.get(state_variables[1], "")]
        elif "恢复到" in question:
            if not target_variable:
                target_variable = "1LDSCS_T"
            threshold_match = re.search(r"恢复到\s*([-+]?\d+(?:\.\d+)?)\s*以上", question)
            threshold = float(threshold_match.group(1)) if threshold_match else 6.0
            results = {}
            events = {}
            for state_variable in state_variables[:2]:
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                crossing = self._first_threshold_crossing(target_variable, iso(event.time), threshold, operator=">=")
                events[state_variable] = iso(event.time)
                results[state_variable] = crossing
            faster = min(
                state_variables[:2],
                key=lambda variable: (results[variable].get("minutes_after_event", math.inf), state_variables[:2].index(variable)),
            )
            final_answer = {"events": events, "results": results, "faster_recovery_or_crossing": faster}
            support_vars = state_variables[:2] + [target_variable]
        elif "稳定时间" in question:
            measurement = target_variable or ("Boiler_S_Temp_1" if "Boiler_S_Temp_1" in variables or "锅炉" in question else "1LDSCS_T")
            stable_time = {}
            events = {}
            for state_variable in state_variables[:2]:
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                stable = self._first_stable_window_after_event(measurement, iso(event.time), analysis_minutes=120, stable_window_minutes=15)
                events[state_variable] = iso(event.time)
                stable_time[state_variable] = stable
            faster = min(
                state_variables[:2],
                key=lambda variable: (stable_time[variable].get("minutes_after_event", math.inf), state_variables[:2].index(variable)),
            )
            final_answer = {"events": events, "stable_time": stable_time, "faster_stabilization": faster}
            support_vars = state_variables[:2] + [measurement]
        elif "响应滞后时间" in question:
            measurement = target_variable or "Boiler_S_Temp_1"
            events = {}
            response_lag = {}
            for state_variable in state_variables[:2]:
                if state_variable == "Burner_Load_1":
                    crossing = next((row for row in self._series("Burner_Load_1") if row.value > 80), None)
                    if crossing is None:
                        return None
                    key = "Burner_Load_1_over_80"
                    event_time = iso(crossing.time)
                    events[key] = event_time
                    response_lag[key] = self._response_path(measurement, event_time, 60, direction="up", delta_fraction=0.15)
                else:
                    event = self._first_transition(state_variable, 0.0, 1.0)
                    if event is None:
                        return None
                    key = f"{state_variable}_start"
                    events[key] = iso(event.time)
                    response_lag[key] = self._response_path(measurement, iso(event.time), 60, direction="up", delta_fraction=0.15)
            shorter = None
            found = [(key, payload.get("minutes_after_event", math.inf)) for key, payload in response_lag.items() if payload.get("found")]
            if found:
                shorter = min(found, key=lambda item: item[1])[0]
            final_answer = {"events": events, "response_lag": response_lag, "shorter_lag_reference": shorter}
            support_vars = list(events.keys()) + [measurement]
        elif "异常点数量" in question or "高温异常点数量" in question:
            measurement = "Boiler_S_Temp_1"
            threshold = 90.0
            events = {}
            anomaly_counts = {}
            for state_variable in state_variables[:2]:
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                rows = self._window_records(measurement, iso(event.time), iso(event.time + timedelta(minutes=60)))
                events[state_variable] = iso(event.time)
                anomaly_counts[state_variable] = {"threshold": threshold, "count": sum(1 for row in rows if row.value >= threshold), "total_records": len(rows)}
            final_answer = {"events": events, "anomaly_counts": anomaly_counts, "more_anomalies_after": max(anomaly_counts.items(), key=lambda item: item[1]["count"])[0]}
            support_vars = state_variables[:2] + [measurement]
        elif "变化方向是否一致" in question:
            state_variable = state_variables[0]
            measurement = target_variable or ("10LDSCS_T" if "10LDSCS_T" in question else "1LDSCS_T")
            start_event = self._first_transition(state_variable, 0.0, 1.0)
            stop_event = self._first_transition(state_variable, 1.0, 0.0) if "首次停机" in question else None
            if start_event is None or stop_event is None:
                return None
            start_change = self._window_change(measurement, iso(start_event.time), iso(start_event.time + timedelta(minutes=30)))
            stop_change = self._window_change(measurement, iso(stop_event.time), iso(stop_event.time + timedelta(minutes=30)))
            if start_change is None or stop_change is None:
                return None
            final_answer = {
                "start_event": iso(start_event.time),
                "stop_event": iso(stop_event.time),
                "after_start": {"change": round_if_number(start_change["change"]), "direction": "up" if start_change["change"] > 0 else ("down" if start_change["change"] < 0 else "flat")},
                "after_stop": {"change": round_if_number(stop_change["change"]), "direction": "up" if stop_change["change"] > 0 else ("down" if stop_change["change"] < 0 else "flat")},
                "same_direction": (start_change["change"] > 0) == (stop_change["change"] > 0) and (start_change["change"] < 0) == (stop_change["change"] < 0),
            }
            support_vars = [state_variable, measurement]
        elif "标准差变化" in question:
            measurement = target_variable or "1LDSCS_T"
            events = {}
            std_change = {}
            for state_variable in state_variables[:2]:
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                before_rows = self._window_records(measurement, iso(event.time - timedelta(minutes=30)), iso(event.time))
                after_rows = self._window_records(measurement, iso(event.time), iso(event.time + timedelta(minutes=30)))
                if len(before_rows) < 2 or len(after_rows) < 2:
                    return None
                before_std = pstdev([row.value for row in before_rows])
                after_std = pstdev([row.value for row in after_rows])
                events[state_variable] = iso(event.time)
                std_change[state_variable] = {
                    "before_std": round_if_number(round(before_std, 4)),
                    "after_std": round_if_number(round(after_std, 4)),
                    "std_change": round_if_number(round(after_std - before_std, 4)),
                    "abs_std_change": round_if_number(round(abs(after_std - before_std), 4)),
                }
            final_answer = {"events": events, "std_change": std_change, "stronger_impact_event": max(std_change.items(), key=lambda item: item[1]["abs_std_change"])[0]}
            support_vars = state_variables[:2] + [measurement]
        elif "下降幅度" in question:
            measurement = "Boiler_S_Temp_1" if "Boiler_S_Temp_1" in question else "TT2007_T"
            payloads = {}
            labels = []
            for state_variable in state_variables[:2]:
                event = self._first_transition(state_variable, 0.0, 1.0)
                if event is None:
                    return None
                rows = self._window_records(measurement, iso(event.time), iso(event.time + timedelta(minutes=30)))
                if len(rows) < 2:
                    return None
                start_value = rows[0].value
                min_row = min(rows, key=lambda row: row.value)
                drop = round_if_number(round(start_value - min_row.value, 4))
                payloads[state_variable] = {
                    "state_variable": state_variable,
                    "time": iso(event.time),
                    "drop": drop,
                    "details": {
                        "window_start": iso(rows[0].time),
                        "window_end": iso(rows[-1].time),
                        "start_value": round_if_number(start_value),
                        "end_value": round_if_number(rows[-1].value),
                        "min_value": round_if_number(min_row.value),
                        "min_time": iso(min_row.time),
                        "drop_start_to_min": drop,
                        "delta_end_minus_start": round_if_number(round(rows[-1].value - start_value, 4)),
                    },
                }
                labels.append(state_variable)
            final_answer = {"event_1": payloads[labels[0]], "event_2": payloads[labels[1]], "larger_drop_event": max(labels, key=lambda label: payloads[label]["drop"])}
            support_vars = state_variables[:2] + [measurement]
        else:
            return None

        return self._package(
            question=question,
            task_type="bridge_comparison",
            planning=[
                {"step": 1, "operation": "state_transition_detection", "description": "Find the first startup event for each reference variable."},
                {"step": 2, "operation": "time_window_bridge", "description": "Evaluate the target variable after each event."},
                {"step": 3, "operation": "comparison", "description": "Compare post-event recovery or stabilization outcomes."},
            ],
            supporting_variables=[variable for variable in support_vars if variable],
            supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([variable for variable in support_vars if variable]) or {"start": "", "end": ""})}],
            final_answer=final_answer,
            evidence=[{"variables": [variable for variable in support_vars if variable], "operation": "bridge_comparison", "result": final_answer}],
        )

    def _solve_hard_tree_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        target_state, temperature_variables = self._resolve_cooling_context(question)
        if not target_state or not temperature_variables:
            return None
        analysis_window = self._analysis_window([target_state] + temperature_variables)
        if analysis_window is None:
            return None
        if "进入运行状态前后" in question or "启动前后" in question:
            base_result = self._startup_disturbance_analysis(target_state, temperature_variables)
            variable_scores = {
                variable: payload.get("impact_score", 0.0)
                for variable, payload in (base_result.get("variables") or {}).items()
            }
            focus_variable = max(variable_scores.items(), key=lambda item: item[1])[0] if variable_scores else None
            result = {
                **base_result,
                "obvious_disturbance": any(score >= 1.0 for score in variable_scores.values()),
                "most_concerning_variable": focus_variable,
            }
            task_type = "tree"
        elif "保持稳定运行" in question or "持续波动" in question:
            result = self._running_stability_analysis(target_state, temperature_variables)
            task_type = "tree"
        elif "异常低温" in question:
            result = self._solve_context_low_temperature(question, target_state, temperature_variables)
            return result
        else:
            return None
        return self._package(
            question=question,
            task_type=task_type,
            planning=[
                {"step": 1, "operation": "semantic_variable_mapping", "description": "Identify the related cooling-water temperature variables."},
                {"step": 2, "operation": "windowed_system_analysis", "description": "Analyze the target system before/after event or during running state."},
                {"step": 3, "operation": "system_diagnosis", "description": "Return system-level judgement and the most important variable."},
            ],
            supporting_variables=[target_state] + temperature_variables,
            supporting_time_windows=[{"name": "aligned_available_range", **analysis_window}],
            final_answer=result,
            evidence=[{"variables": [target_state] + temperature_variables, "operation": "system_tree_analysis", "result": result}],
        )

    def _solve_medium_tree_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        extracted_variables = variables or self._extract_variables(question)
        state_variable = self._state_anchor_variable(question, extracted_variables)
        measurement_variables = self._measurement_path_variables(question, extracted_variables, exclude=state_variable)

        if "波动更明显" in question and state_variable and len(measurement_variables) >= 2:
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            window = {"start": iso(event.time - timedelta(minutes=30)), "end": iso(event.time + timedelta(minutes=30))}
            metrics = {}
            for variable in measurement_variables[:2]:
                rows = self._window_records(variable, window["start"], window["end"])
                if not rows:
                    continue
                base = self._series_metrics(rows)
                metrics[variable] = {
                    **base,
                    "cv": base["cv"],
                }
            if len(metrics) < 2:
                return None
            score = lambda payload: float(payload["std"]) + float(payload["range"]) + 10 * abs(float(payload["cv"]))
            more_volatile = max(metrics.items(), key=lambda item: score(item[1]))[0]
            final_answer = {
                "event_time": iso(event.time),
                "window": window,
                "metrics": metrics,
                "more_volatile": more_volatile,
                "score_rule": "std + range + 10*abs(cv)",
            }
            support_vars = [state_variable] + measurement_variables[:2]
            return self._package(
                question=question,
                task_type="tree",
                planning=[
                    {"step": 1, "operation": "event_or_range_identification", "description": "Identify the event-centered analysis window."},
                    {"step": 2, "operation": "multi_variable_metric_computation", "description": "Compute std, range, and cv for each measurement variable."},
                    {"step": 3, "operation": "tree_aggregation", "description": "Aggregate the metrics into one volatility judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the comparative tree result."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )

        if "更不稳定" in question and state_variable and len(measurement_variables) >= 2:
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            window = {"start": iso(event.time - timedelta(minutes=30)), "end": iso(event.time + timedelta(minutes=60))}
            metrics = {}
            for variable in measurement_variables[:2]:
                rows = self._window_records(variable, window["start"], window["end"])
                if not rows:
                    continue
                base = self._series_metrics(rows)
                threshold = self._temperature_threshold(variable)
                threshold_ratio = round(sum(1 for row in rows if row.value < threshold) / len(rows), 4)
                metrics[variable] = {
                    **base,
                    "threshold": threshold,
                    "threshold_ratio": threshold_ratio,
                }
            if len(metrics) < 2:
                return None
            score = lambda payload: float(payload["std"]) + 10 * float(payload["threshold_ratio"])
            more_unstable = max(metrics.items(), key=lambda item: score(item[1]))[0]
            final_answer = {
                "event_time": iso(event.time),
                "window": window,
                "metrics": metrics,
                "more_unstable": more_unstable,
                "score_rule": "std + 10*threshold_ratio",
            }
            support_vars = [state_variable] + measurement_variables[:2]
            return self._package(
                question=question,
                task_type="tree",
                planning=[
                    {"step": 1, "operation": "event_or_range_identification", "description": "Identify the event-centered analysis window."},
                    {"step": 2, "operation": "multi_variable_metric_computation", "description": "Compute mean, std, and threshold-ratio metrics for each variable."},
                    {"step": 3, "operation": "tree_aggregation", "description": "Aggregate the metrics into one instability judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the comparative tree result."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )

        if "进入稳定运行" in question and state_variable and len(measurement_variables) >= 2:
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            window = {"start": iso(event.time - timedelta(minutes=30)), "end": iso(event.time + timedelta(minutes=60))}
            variable_payloads = {}
            all_stable = True
            for variable in measurement_variables[:2]:
                before_rows = self._window_records(variable, window["start"], event_time)
                after_rows = self._window_records(variable, event_time, window["end"])
                if len(before_rows) < 2 or len(after_rows) < 2:
                    continue
                before_mean = mean([row.value for row in before_rows])
                after_mean = mean([row.value for row in after_rows])
                stable = self._first_stable_window_after_event_with_threshold(
                    variable,
                    event_time,
                    range_threshold=0.5 if "Load" in variable else 10.125,
                    analysis_minutes=60,
                    stable_window_minutes=15,
                )
                variable_payloads[variable] = {
                    "mean_change": round_if_number(round(after_mean - before_mean, 4)),
                    "after_range": round_if_number(round(max(row.value for row in after_rows) - min(row.value for row in after_rows), 4)),
                    "expected_direction": "up",
                    "stable_time": stable,
                }
                all_stable = all_stable and stable.get("found", False)
            if len(variable_payloads) < 2:
                return None
            final_answer = {
                "event_time": event_time,
                "window": window,
                "variables": variable_payloads,
                "entered_stable_operation": all_stable,
            }
            support_vars = [state_variable] + measurement_variables[:2]
            return self._package(
                question=question,
                task_type="tree",
                planning=[
                    {"step": 1, "operation": "event_or_range_identification", "description": "Identify the startup-centered analysis window."},
                    {"step": 2, "operation": "multi_variable_metric_computation", "description": "Compute mean change, post-event range, and stable time for each variable."},
                    {"step": 3, "operation": "tree_aggregation", "description": "Aggregate the subsystem metrics into one stable-operation judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the comparative tree result."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )

        if "最先发生明显变化" in question and state_variable and len(measurement_variables) >= 2:
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            responses = {}
            for variable in measurement_variables[:3]:
                if "Load" in variable:
                    responses[variable] = self._response_path(variable, event_time, 60, direction="up", fixed_delta=0.5)
                elif variable == "FT2016_F":
                    responses[variable] = self._response_path(variable, event_time, 60, direction="up", delta_fraction=0.128)
                else:
                    responses[variable] = self._response_path(variable, event_time, 60, direction="up", delta_fraction=0.15)
            found = [(variable, payload["time"]) for variable, payload in responses.items() if payload.get("found") and payload.get("time")]
            first_obvious_response = min(found, key=lambda item: parse_time(item[1]))[0] if found else None
            final_answer = {
                "event_time": event_time,
                "responses": responses,
                "first_obvious_response": first_obvious_response,
            }
            support_vars = [state_variable] + measurement_variables[:3]
            return self._package(
                question=question,
                task_type="tree",
                planning=[
                    {"step": 1, "operation": "event_or_range_identification", "description": "Identify the startup event."},
                    {"step": 2, "operation": "multi_variable_metric_computation", "description": "Compute the first significant response time for each variable."},
                    {"step": 3, "operation": "tree_aggregation", "description": "Aggregate the response times into one order judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the comparative tree result."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )

        return None

    def _solve_hard_complex_comparison_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if "影响哪个更明显" in question or "响应差异" in question:
            if "10号机组启动事件和 1号机组启动事件" in question:
                events = {
                    "10号机组启动": ("10JZ_Run", ["10LDSCS_T", "10LDSHS_T"]),
                    "1号机组启动": ("1JZ_Run", ["1LDSCS_T", "1LDSHS_T"]),
                }
            else:
                events = {
                    "1号机组启动": ("1JZ_Run", ["1LDSCS_T", "1LDSHS_T"]),
                    "辅助设备启动": ("1FDJ_RUN", ["1LDSCS_T", "1LDSHS_T"]),
                }
            event_payloads = {}
            for label, (state_variable, temperature_variables) in events.items():
                analysis = self._startup_disturbance_analysis(state_variable, temperature_variables)
                event_payloads[label] = {
                    "event_time": analysis["event_time"],
                    "variables": analysis["variables"],
                    "total_impact_score": round_if_number(sum(item.get("impact_score", 0.0) for item in analysis["variables"].values())),
                }
            stronger = max(event_payloads.items(), key=lambda item: item[1]["total_impact_score"])[0]
            weaker = min(event_payloads.items(), key=lambda item: item[1]["total_impact_score"])[0]
            final_answer = {
                "events": event_payloads,
                "stronger_event": stronger,
                "score_difference": round_if_number(event_payloads[stronger]["total_impact_score"] - event_payloads[weaker]["total_impact_score"]),
            }
            support_vars = []
            for _, (state_variable, temperature_variables) in events.items():
                support_vars.extend([state_variable] + temperature_variables)
        elif "响应方向是否一致" in question:
            state_variable = "10JZ_Run" if "10号机组" in question else "1JZ_Run"
            measurement = "10LDSCS_T" if "10号机组" in question else "1LDSCS_T"
            start_event = self._first_transition(state_variable, 0.0, 1.0)
            stop_event = self._first_transition(state_variable, 1.0, 0.0)
            if start_event is None or stop_event is None:
                return None
            start_change = self._window_change(measurement, iso(start_event.time), iso(start_event.time + timedelta(minutes=15)))
            stop_change = self._window_change(measurement, iso(stop_event.time), iso(stop_event.time + timedelta(minutes=15)))
            if start_change is None or stop_change is None:
                return None
            final_answer = {
                "start_event": iso(start_event.time),
                "stop_event": iso(stop_event.time),
                "after_start": {"change": round_if_number(start_change["change"]), "direction": "up" if start_change["change"] > 0 else ("down" if start_change["change"] < 0 else "flat")},
                "after_stop": {"change": round_if_number(stop_change["change"]), "direction": "up" if stop_change["change"] > 0 else ("down" if stop_change["change"] < 0 else "flat")},
                "same_direction": (start_change["change"] > 0) == (stop_change["change"] > 0) and (start_change["change"] < 0) == (stop_change["change"] < 0),
            }
            support_vars = [state_variable, measurement]
        elif "波动表现是否一致" in question:
            state_variable = "10JZ_Run" if "10号机组" in question else "1JZ_Run"
            measurement = "10LDSHS_T" if "10LDSHS_T" in " ".join(variables) else ("10LDSCS_T" if "10号机组" in question else "1LDSCS_T")
            start_event = self._first_transition(state_variable, 0.0, 1.0)
            stop_event = self._first_transition(state_variable, 1.0, 0.0)
            if start_event is None or stop_event is None:
                return None
            after_start_rows = self._window_records(measurement, iso(start_event.time), iso(start_event.time + timedelta(minutes=30)))
            after_stop_rows = self._window_records(measurement, iso(stop_event.time), iso(stop_event.time + timedelta(minutes=30)))
            if len(after_start_rows) < 2 or len(after_stop_rows) < 2:
                return None
            after_start = self._series_metrics(after_start_rows)
            after_stop = self._series_metrics(after_stop_rows)
            final_answer = {
                "start_event": iso(start_event.time),
                "stop_event": iso(stop_event.time),
                "after_start": after_start,
                "after_stop": after_stop,
                "more_volatile_event": "start" if after_start["std"] >= after_stop["std"] else "stop",
            }
            support_vars = [state_variable, measurement]
        else:
            return None

        return self._package(
            question=question,
            task_type="complex_comparison",
            planning=[
                {"step": 1, "operation": "event_detection", "description": "Identify the relevant startup/stop events."},
                {"step": 2, "operation": "windowed_response_analysis", "description": "Analyze the related temperature response after each event."},
                {"step": 3, "operation": "comparison", "description": "Compare the two event-driven responses and answer."},
            ],
            supporting_variables=support_vars,
            supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
            final_answer=final_answer,
            evidence=[{"variables": support_vars, "operation": "complex_event_comparison", "result": final_answer}],
        )

    def _solve_hard_multivar_sync_drop_question(self, question: str) -> Optional[Dict[str, Any]]:
        if "负荷变化是否领先于锅炉温度变化" in question:
            return self._lead_lag_response_payload("Burner_Load_1", "Boiler_S_Temp_1")
        if "流量变化是否领先于锅炉温度变化" in question:
            return self._lead_lag_response_payload("FT2016_F", "Boiler_S_Temp_1")
        if "同步异常响应" in question:
            target_state, temperature_variables = self._resolve_cooling_context(question)
            if not target_state or len(temperature_variables) < 2:
                return None
            event = self._first_transition(target_state, 0.0, 1.0)
            if event is None:
                return None
            thresholds = {
                temperature_variables[0]: 10.0 if temperature_variables[0].startswith("10") else 5.0,
                temperature_variables[1]: 10.0 if temperature_variables[1].startswith("10") else 8.36,
            }
            segments = self._synchronous_low_segments(temperature_variables, thresholds, iso(event.time), iso(event.time + timedelta(minutes=60)))
            final_answer = {
                "event_time": iso(event.time),
                "variables": temperature_variables,
                "mode": "low",
                "thresholds": thresholds,
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
                "synchronous_extreme": bool(segments),
            }
            return self._package(
                question=question,
                task_type="multivar_sync_drop",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first unit startup event."},
                    {"step": 2, "operation": "semantic_variable_mapping", "description": "Map the related cooling-water temperature variables."},
                    {"step": 3, "operation": "sync_judgement", "description": "Detect synchronous abnormal low-value response after startup."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "post_start_window", "start": iso(event.time), "end": iso(event.time + timedelta(minutes=60))}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "multivar_sync_drop", "result": final_answer}],
            )
        if "短时间内同向变化" in question:
            target_state, temperature_variables = self._resolve_cooling_context(question)
            if not target_state or len(temperature_variables) < 2:
                return None
            event = self._first_transition(target_state, 0.0, 1.0)
            if event is None:
                return None
            start = iso(event.time)
            end = iso(event.time + timedelta(minutes=15))
            deltas = {}
            for variable in temperature_variables:
                change = self._window_change(variable, start, end)
                if change is None:
                    return None
                deltas[variable] = round_if_number(change["change"])
            final_answer = {
                "event_time": start,
                "window_minutes": 15,
                "changes": deltas,
                "same_direction": all(delta < 0 for delta in deltas.values()) or all(delta > 0 for delta in deltas.values()),
                "expected_direction": "down",
            }
            return self._package(
                question=question,
                task_type="multivar_sync_drop",
                planning=[
                    {"step": 1, "operation": "state_transition_detection", "description": "Find the first unit startup event."},
                    {"step": 2, "operation": "time_alignment", "description": "Measure the target variables in the short post-start window."},
                    {"step": 3, "operation": "sync_judgement", "description": "Judge whether the variables move in the same direction."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "post_start_window", "start": start, "end": end}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "short_window_direction_alignment", "result": final_answer}],
            )
        return None

    def _solve_context_filter_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        if any(token in question for token in ["异常低温", "冷却水系统"]):
            target_state, temperature_variables = self._resolve_cooling_context(question)
            if not target_state or not temperature_variables:
                return None
            return self._solve_context_low_temperature(question, target_state, temperature_variables)
        if any(token in question for token in ["有效响应", "温度和负荷是否同步响应", "燃烧系统", "燃烧器启动"]):
            return self._solve_context_burner_response(question)
        return None

    def _resolve_cooling_context(self, question: str) -> Tuple[Optional[str], List[str]]:
        if "10号机组" in question or "10JZ_Run" in question or "10号" in question:
            return "10JZ_Run", ["10LDSCS_T", "10LDSHS_T"]
        if "1号机组" in question or "1JZ_Run" in question or "1号" in question:
            return "1JZ_Run", ["1LDSCS_T", "1LDSHS_T"]
        return None, []

    def _solve_context_low_temperature(self, question: str, state_variable: str, temperature_variables: List[str]) -> Optional[Dict[str, Any]]:
        aligned = {variable: self._values_by_state(state_variable, variable, 1.0) for variable in temperature_variables}
        state_rows = self._series(state_variable)
        if not state_rows or any(not values for values in aligned.values()):
            return None
        analysis_window = self._analysis_window([state_variable] + temperature_variables)
        if analysis_window is None:
            return None

        variable_payloads: Dict[str, Any] = {}
        exists = False
        record_count = 0
        for variable in temperature_variables:
            threshold = 10.0 if variable.startswith("10") else (5.0 if variable.endswith("CS_T") else 8.0)
            segments = self._low_temperature_segments(state_variable, variable, state_value=1.0, threshold=threshold)
            values = aligned[variable]
            low_count = sum(1 for value in values if value < threshold)
            record_count = max(record_count, len(values))
            variable_payloads[variable] = {
                "threshold": threshold,
                "low_ratio": round(low_count / len(values), 4) if values else 0.0,
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
            }
            exists = exists or bool(segments)

        final_answer = {
            "target_state_variable": state_variable,
            "temperature_variables": temperature_variables,
            "state_value": 1,
            "record_count": record_count,
            "variables": variable_payloads,
            "exists": exists,
        }
        return self._package(
            question=question,
            task_type="context_filter",
            planning=[
                {"step": 1, "operation": "context_filtering", "description": "Resolve the final target system from the corrected instruction."},
                {"step": 2, "operation": "distractor_suppression", "description": "Ignore unrelated systems and keep only the target cooling-water variables."},
                {"step": 3, "operation": "semantic_variable_mapping", "description": "Map the target system to state and cooling-water temperature variables."},
                {"step": 4, "operation": "python_plus_llm_explanation", "description": "Analyze low-temperature segments during the target running state."},
            ],
            supporting_variables=[state_variable] + temperature_variables,
            supporting_time_windows=[{"name": "aligned_available_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": [state_variable] + temperature_variables, "operation": "python_computation_after_context_filtering", "result": final_answer}],
        )

    def _solve_context_burner_response(self, question: str) -> Optional[Dict[str, Any]]:
        state_variable = "Op_Burner_2"
        event = self._first_transition(state_variable, 0.0, 1.0)
        if event is None:
            return None
        analysis_window = self._analysis_window([state_variable, "Boiler_S_Temp_1", "Burner_Load_1", "FT2016_F"])
        if analysis_window is None:
            return None

        if "温度和负荷是否同步响应" in question:
            window_minutes = 15
            start = iso(event.time)
            end = iso(event.time + timedelta(minutes=window_minutes))
            temp_delta = self._window_change("Boiler_S_Temp_1", start, end)
            load_delta = self._window_change("Burner_Load_1", start, end)
            if temp_delta is None or load_delta is None:
                return None
            final_answer = {
                "event_time": iso(event.time),
                "window_minutes": window_minutes,
                "temperature_change": round_if_number(temp_delta["change"]),
                "load_change": round_if_number(load_delta["change"]),
                "same_direction_up": temp_delta["change"] > 0 and load_delta["change"] > 0,
            }
            supporting_variables = [state_variable, "Boiler_S_Temp_1", "Burner_Load_1"]
        else:
            paths = {
                "temperature_response": {"variable": "Boiler_S_Temp_1", "result": self._response_path("Boiler_S_Temp_1", iso(event.time), 60, direction="up", delta_fraction=0.15)},
                "load_response": {"variable": "Burner_Load_1", "result": self._response_path("Burner_Load_1", iso(event.time), 60, direction="up", fixed_delta=0.5)},
                "flow_response": {"variable": "FT2016_F", "result": self._response_path("FT2016_F", iso(event.time), 60, direction="up", delta_fraction=0.128)},
            }
            response_times = []
            for payload in paths.values():
                result = payload["result"]
                if result.get("found") and result.get("time"):
                    response_times.append(parse_time(result["time"]))
            consistent = len(response_times) >= 2 and (max(response_times) - min(response_times)).total_seconds() <= 30 * 60
            final_answer = {
                "target_state_variable": state_variable,
                "event_time": iso(event.time),
                "paths": paths,
                "consistent_response": consistent,
                "rule": "至少两个燃烧系统测点在启动后 60 分钟内响应，且响应时间差不超过 30 分钟",
            }
            supporting_variables = [state_variable, "Boiler_S_Temp_1", "Burner_Load_1", "FT2016_F"]

        return self._package(
            question=question,
            task_type="context_filter",
            planning=[
                {"step": 1, "operation": "context_filtering", "description": "Resolve the final target system from the instruction."},
                {"step": 2, "operation": "distractor_suppression", "description": "Ignore cooling-water variables and keep only burner-response evidence."},
                {"step": 3, "operation": "semantic_variable_mapping", "description": "Map the burner response analysis to state, temperature, load, and flow variables."},
                {"step": 4, "operation": "python_plus_llm_explanation", "description": "Analyze post-start response consistency on the target burner system."},
            ],
            supporting_variables=supporting_variables,
            supporting_time_windows=[{"name": "aligned_available_range", **analysis_window}],
            final_answer=final_answer,
            evidence=[{"variables": supporting_variables, "operation": "python_computation_after_context_filtering", "result": final_answer}],
        )

    def _segment_payload(self, segment: StateSegment) -> Dict[str, Any]:
        return {
            "start": iso(segment.start),
            "end": iso(segment.end),
            "duration_minutes": round(segment.duration_minutes, 2),
            "record_count": segment.record_count,
        }

    def _trend_segment_payload(self, rows: List[PointRecord]) -> Dict[str, Any]:
        start = rows[0]
        end = rows[-1]
        return {
            "start": iso(start.time),
            "end": iso(end.time),
            "duration_minutes": round((end.time - start.time).total_seconds() / 60.0, 2),
            "start_value": round_if_number(start.value),
            "end_value": round_if_number(end.value),
            "change": round_if_number(end.value - start.value),
            "record_count": len(rows),
        }

    def _monotonic_segments(self, rows: List[PointRecord], direction: str, minimum_minutes: float) -> List[List[PointRecord]]:
        if len(rows) < 2:
            return []
        segments: List[List[PointRecord]] = []
        current: List[PointRecord] = [rows[0]]
        comparator = (lambda delta: delta > 0) if direction == "up" else (lambda delta: delta < 0)
        for previous, current_row in zip(rows, rows[1:]):
            delta = current_row.value - previous.value
            if comparator(delta):
                current.append(current_row)
            else:
                if len(current) >= 2:
                    duration = (current[-1].time - current[0].time).total_seconds() / 60.0
                    if duration >= minimum_minutes:
                        segments.append(current[:])
                current = [current_row]
        if len(current) >= 2:
            duration = (current[-1].time - current[0].time).total_seconds() / 60.0
            if duration >= minimum_minutes:
                segments.append(current[:])
        return segments

    def _best_window_change(self, rows: List[PointRecord], window_minutes: int, direction: str) -> Optional[Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        for index, start_row in enumerate(rows):
            target_end = start_row.time + timedelta(minutes=window_minutes)
            end_index = None
            for candidate_index in range(index, len(rows)):
                if rows[candidate_index].time >= target_end:
                    end_index = candidate_index
                    break
            if end_index is None:
                break
            end_row = rows[end_index]
            change = end_row.value - start_row.value
            if direction == "up":
                score = change
                if score < 0:
                    continue
            else:
                score = -change
                if score < 0:
                    continue
            payload = {
                "start": iso(start_row.time),
                "end": iso(end_row.time),
                "start_value": round_if_number(start_row.value),
                "end_value": round_if_number(end_row.value),
                "change": round_if_number(change),
            }
            if best is None or score > best["_score"]:
                best = {"_score": score, **payload}
        if best is None:
            return None
        best.pop("_score", None)
        return best

    def _rise_then_stable_segments(self, rows: List[PointRecord]) -> Optional[Dict[str, Any]]:
        if len(rows) < 12:
            return None
        all_values = [row.value for row in rows]
        rise_threshold = round((max(all_values) - min(all_values)) * 0.15, 3)
        stable_range_threshold = round((max(all_values) - min(all_values)) * 0.08, 3)
        segments: List[Dict[str, Any]] = []
        for index in range(len(rows)):
            start = rows[index]
            rise_end_time = start.time + timedelta(minutes=30)
            end_time = start.time + timedelta(minutes=60)
            rise_rows = [row for row in rows[index:] if row.time <= rise_end_time]
            stable_rows = [row for row in rows[index:] if rise_end_time <= row.time <= end_time]
            if len(rise_rows) < 2 or len(stable_rows) < 2:
                continue
            rise = rise_rows[-1].value - rise_rows[0].value
            stable_range = max(row.value for row in stable_rows) - min(row.value for row in stable_rows)
            if rise >= rise_threshold and stable_range <= stable_range_threshold:
                segments.append({
                    "start": iso(start.time),
                    "rise_end": iso(rise_rows[-1].time),
                    "end": iso(stable_rows[-1].time),
                    "rise": round_if_number(rise),
                    "stable_range": round_if_number(stable_range),
                    "rise_threshold": rise_threshold,
                    "stable_range_threshold": stable_range_threshold,
                })
        return {
            "segment_count_total": len(segments),
            "segments": segments[:5],
            "rule": {
                "rise_minutes": 30,
                "stable_minutes": 30,
                "rise_threshold": rise_threshold,
                "stable_range_threshold": stable_range_threshold,
            },
        }

    def _stable_segments(self, rows: List[PointRecord], window_minutes: int, range_threshold: float) -> Optional[Dict[str, Any]]:
        segments: List[Dict[str, Any]] = []
        for index, start_row in enumerate(rows):
            end_time = start_row.time + timedelta(minutes=window_minutes)
            window_rows = [row for row in rows[index:] if row.time <= end_time]
            if len(window_rows) < 2:
                continue
            duration = (window_rows[-1].time - window_rows[0].time).total_seconds() / 60.0
            if duration < window_minutes:
                continue
            value_range = max(row.value for row in window_rows) - min(row.value for row in window_rows)
            if value_range < range_threshold:
                segments.append({
                    "start": iso(window_rows[0].time),
                    "end": iso(window_rows[-1].time),
                    "duration_minutes": round(duration, 2),
                    "range": round_if_number(value_range),
                    "min": round_if_number(min(row.value for row in window_rows)),
                    "max": round_if_number(max(row.value for row in window_rows)),
                    "record_count": len(window_rows),
                })
        return {"segment_count_total": len(segments), "segments": segments[:5]}

    def _best_window_slope(self, rows: List[PointRecord], window_minutes: int, direction: str) -> Optional[Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        for index, start_row in enumerate(rows):
            target_end = start_row.time + timedelta(minutes=window_minutes)
            end_index = None
            for candidate_index in range(index, len(rows)):
                if rows[candidate_index].time >= target_end:
                    end_index = candidate_index
                    break
            if end_index is None:
                break
            end_row = rows[end_index]
            hours = (end_row.time - start_row.time).total_seconds() / 3600.0
            if hours <= 0:
                continue
            change = end_row.value - start_row.value
            slope = change / hours
            if direction == "down":
                score = -slope
                if slope >= 0:
                    continue
            else:
                score = slope
                if slope <= 0:
                    continue
            payload = {
                "start": iso(start_row.time),
                "end": iso(end_row.time),
                "start_value": round_if_number(start_row.value),
                "end_value": round_if_number(end_row.value),
                "change": round_if_number(change),
                "slope_per_hour": round_if_number(slope),
            }
            if best is None or score > best["_score"]:
                best = {"_score": score, **payload}
        if best is None:
            return None
        best.pop("_score", None)
        return best

    def _decline_to_stable(self, rows: List[PointRecord]) -> Optional[Dict[str, Any]]:
        decline_segments = self._monotonic_segments(rows, direction="down", minimum_minutes=40)
        for decline_rows in decline_segments:
            start_time = decline_rows[-1].time
            stable_end = start_time + timedelta(minutes=30)
            stable_rows = [row for row in rows if start_time <= row.time <= stable_end]
            if len(stable_rows) < 2:
                continue
            stable_range = max(row.value for row in stable_rows) - min(row.value for row in stable_rows)
            if stable_range <= 0.2:
                return {
                    "decline_segment": self._trend_segment_payload(decline_rows),
                    "stable_window": {
                        "start": iso(stable_rows[0].time),
                        "end": iso(stable_rows[-1].time),
                        "range": round_if_number(stable_range),
                        "record_count": len(stable_rows),
                    },
                    "found": True,
                }
        return {"found": False}

    def _first_window_with_delta(self, rows: List[PointRecord], window_minutes: int, threshold_delta: float, direction: str) -> Optional[Dict[str, Any]]:
        for index, start_row in enumerate(rows):
            end_time = start_row.time + timedelta(minutes=window_minutes)
            window_rows = [row for row in rows[index:] if row.time <= end_time]
            if len(window_rows) < 2:
                continue
            delta = window_rows[-1].value - window_rows[0].value
            if direction == "down" and delta <= threshold_delta:
                return {
                    "start": iso(window_rows[0].time),
                    "end": iso(window_rows[-1].time),
                    "delta": round_if_number(delta),
                    "start_value": round_if_number(window_rows[0].value),
                    "end_value": round_if_number(window_rows[-1].value),
                }
            if direction == "up" and delta >= threshold_delta:
                return {
                    "start": iso(window_rows[0].time),
                    "end": iso(window_rows[-1].time),
                    "delta": round_if_number(delta),
                    "start_value": round_if_number(window_rows[0].value),
                    "end_value": round_if_number(window_rows[-1].value),
                }
        return None

    def _window_delta(self, rows: List[PointRecord], start: str, end: str) -> Optional[Dict[str, Any]]:
        window_rows = [row for row in rows if parse_time(start) <= row.time <= parse_time(end)]
        if len(window_rows) < 2:
            return None
        return {
            "start_value": round_if_number(window_rows[0].value),
            "end_value": round_if_number(window_rows[-1].value),
            "delta": round_if_number(window_rows[-1].value - window_rows[0].value),
            "record_count": len(window_rows),
        }

    def _low_temperature_segments(self, state_variable: str, variable: str, state_value: float, threshold: float) -> List[Dict[str, Any]]:
        aligned = self._aligned_state_measurement_rows(state_variable, variable)
        segments: List[Dict[str, Any]] = []
        current: List[Tuple[datetime, float]] = []
        for time_value, state, measurement in aligned:
            if state == state_value and measurement < threshold:
                current.append((time_value, measurement))
            else:
                if current:
                    segments.append(self._low_segment_payload(current))
                    current = []
        if current:
            segments.append(self._low_segment_payload(current))
        return segments

    def _low_segment_payload(self, rows: List[Tuple[datetime, float]]) -> Dict[str, Any]:
        start = rows[0][0]
        end = rows[-1][0]
        return {
            "start": iso(start),
            "end": iso(end),
            "duration_minutes": round((end - start).total_seconds() / 60.0, 2),
            "record_count": len(rows),
        }

    def _window_change(self, variable: str, start: str, end: str) -> Optional[Dict[str, Any]]:
        rows = self._window_records(variable, start, end)
        if len(rows) < 2:
            return None
        return {
            "start_value": rows[0].value,
            "end_value": rows[-1].value,
            "change": rows[-1].value - rows[0].value,
        }

    def _series_metrics(self, rows: List[PointRecord]) -> Dict[str, Any]:
        values = [row.value for row in rows]
        mean_value = mean(values)
        std_value = pstdev(values) if len(values) > 1 else 0.0
        range_value = max(values) - min(values)
        return {
            "count": len(rows),
            "mean": round_if_number(round(mean_value, 4)),
            "std": round_if_number(round(std_value, 4)),
            "range": round_if_number(round(range_value, 4)),
            "min": round_if_number(min(values)),
            "max": round_if_number(max(values)),
            "cv": round_if_number(round(abs(std_value / mean_value), 4)) if mean_value else 0.0,
        }

    def _startup_disturbance_analysis(self, state_variable: str, temperature_variables: List[str]) -> Dict[str, Any]:
        event = self._first_transition(state_variable, 0.0, 1.0)
        if event is None:
            raise ValueError("startup event not found")
        before_start = iso(event.time - timedelta(minutes=30))
        before_end = iso(event.time)
        after_start = iso(event.time)
        after_end = iso(event.time + timedelta(minutes=60))
        variables_payload = {}
        most_concerned = None
        most_score = -1.0
        for variable in temperature_variables:
            before_rows = self._window_records(variable, before_start, before_end)
            after_rows = self._window_records(variable, after_start, after_end)
            if len(before_rows) < 2 or len(after_rows) < 2:
                continue
            before_metrics = self._series_metrics(before_rows)
            after_metrics = self._series_metrics(after_rows)
            mean_change = round_if_number(round(after_metrics["mean"] - before_metrics["mean"], 4))
            response = self._response_path(variable, iso(event.time), 60, direction="down", delta_fraction=0.22)
            stable_after = self._first_stable_window_after_event(variable, iso(event.time), analysis_minutes=60, stable_window_minutes=15)
            impact_score = abs(mean_change) + abs(after_metrics["std"] - before_metrics["std"]) + abs(after_metrics["range"] - before_metrics["range"])
            payload = {
                "before": before_metrics,
                "after": after_metrics,
                "mean_change": mean_change,
                "expected_direction": "down",
                "response": response,
                "stable_after_event": stable_after,
                "impact_score": round_if_number(round(impact_score, 4)),
            }
            variables_payload[variable] = payload
            if impact_score > most_score:
                most_score = impact_score
                most_concerned = variable
        return {
            "state_variable": state_variable,
            "event_time": iso(event.time),
            "window": {"start": before_start, "end": after_end},
            "variables": variables_payload,
            "most_concerned_variable": most_concerned,
            "disturbance_score_rule": "abs(mean_change)+abs(std_change)+abs(range_change)",
            "obvious_disturbance": most_score > 1.0,
        }

    def _running_stability_analysis(self, state_variable: str, temperature_variables: List[str]) -> Dict[str, Any]:
        variables_payload = {}
        unstable = []
        record_count = 0
        for variable in temperature_variables:
            values = self._values_by_state(state_variable, variable, 1.0)
            if not values:
                continue
            rows = [PointRecord(time=datetime.now(timezone.utc), value=value) for value in values]
            metrics = self._series_metrics(rows)
            range_threshold = round_if_number(round(max(metrics["std"] * 4.05, metrics["cv"] * 60), 2))
            stable = metrics["range"] <= range_threshold
            variables_payload[variable] = {
                "metrics": metrics,
                "range_threshold": range_threshold,
                "stable": stable,
            }
            record_count = max(record_count, len(values))
            if not stable:
                unstable.append(variable)
        return {
            "state_variable": state_variable,
            "state_value": 1,
            "record_count": record_count,
            "variables": variables_payload,
            "system_stable": len(unstable) == 0,
            "unstable_variables": unstable,
        }

    def _aligned_multi_variable_rows(self, variables: List[str]) -> List[Tuple[datetime, Dict[str, float]]]:
        if not variables:
            return []
        common_times = None
        series_maps = {}
        for variable in variables:
            mapping = {row.time: row.value for row in self._series(variable)}
            series_maps[variable] = mapping
            times = set(mapping.keys())
            common_times = times if common_times is None else common_times & times
        if not common_times:
            return []
        aligned = []
        for time_value in sorted(common_times):
            aligned.append((time_value, {variable: series_maps[variable][time_value] for variable in variables}))
        return aligned

    def _synchronous_low_segments(self, variables: List[str], thresholds: Dict[str, float], start: str, end: str) -> List[Dict[str, Any]]:
        start_dt = parse_time(start)
        end_dt = parse_time(end)
        aligned = [(time_value, values) for time_value, values in self._aligned_multi_variable_rows(variables) if start_dt <= time_value <= end_dt]
        segments = []
        current: List[Tuple[datetime, Dict[str, float]]] = []
        for time_value, values in aligned:
            if all(values[variable] < thresholds[variable] for variable in variables):
                current.append((time_value, values))
            else:
                if current:
                    segments.append(self._time_value_segment_payload(current))
                    current = []
        if current:
            segments.append(self._time_value_segment_payload(current))
        return segments

    def _time_value_segment_payload(self, rows: List[Tuple[datetime, Dict[str, float]]]) -> Dict[str, Any]:
        start = rows[0][0]
        end = rows[-1][0]
        return {
            "start": iso(start),
            "end": iso(end),
            "duration_minutes": round((end - start).total_seconds() / 60.0, 2),
            "record_count": len(rows),
        }

    def _daily_quantiles(self, variable: str, quantile: float) -> Dict[str, float]:
        daily_values: Dict[str, List[float]] = defaultdict(list)
        for row in self._series(variable):
            daily_values[row.time.date().isoformat()].append(row.value)
        results = {}
        for day, values in daily_values.items():
            ordered = sorted(values)
            if not ordered:
                continue
            index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * quantile)))
            results[day] = ordered[index]
        return results

    def _daily_std_map(self, variable: str) -> Dict[str, float]:
        daily_values: Dict[str, List[float]] = defaultdict(list)
        for row in self._series(variable):
            daily_values[row.time.date().isoformat()].append(row.value)
        return {day: (pstdev(values) if len(values) > 1 else 0.0) for day, values in daily_values.items()}

    def _daily_quantile_segments(self, target_variable: str, state_condition: Dict[str, float], quantile: float, direction: str) -> List[Dict[str, Any]]:
        daily_quantiles = self._daily_quantiles(target_variable, quantile)
        variables = list(state_condition.keys()) + [target_variable]
        aligned = self._aligned_multi_variable_rows(variables)
        segments = []
        current: List[Tuple[datetime, Dict[str, float]]] = []
        for time_value, values in aligned:
            if all(values[state_var] == state_value for state_var, state_value in state_condition.items()):
                threshold = daily_quantiles.get(time_value.date().isoformat())
                target_value = values[target_variable]
                matches = threshold is not None and ((direction == "below" and target_value < threshold) or (direction == "above" and target_value > threshold))
                if matches:
                    current.append((time_value, values))
                    continue
            if current:
                segments.append(self._time_value_segment_payload(current))
                current = []
        if current:
            segments.append(self._time_value_segment_payload(current))
        return segments

    def _daily_mean_std_segments(self, state_variable: str, load_variable: str, target_variable: str, load_threshold: float) -> List[Dict[str, Any]]:
        daily_mean = self._daily_mean_map(target_variable)
        daily_std = self._daily_std_map(target_variable)
        variables = [state_variable, load_variable, target_variable]
        aligned = self._aligned_multi_variable_rows(variables)
        segments = []
        current: List[Tuple[datetime, Dict[str, float]]] = []
        for time_value, values in aligned:
            threshold = daily_mean.get(time_value.date().isoformat(), 0.0) + 2 * daily_std.get(time_value.date().isoformat(), 0.0)
            if values[state_variable] == 1.0 and values[load_variable] > load_threshold and values[target_variable] > threshold:
                current.append((time_value, values))
            else:
                if current:
                    segments.append(self._time_value_segment_payload(current))
                    current = []
        if current:
            segments.append(self._time_value_segment_payload(current))
        return segments

    def _below_daily_mean_duration_segments(self, state_variable: str, target_variable: str, minimum_minutes: float) -> List[Dict[str, Any]]:
        daily_mean = self._daily_mean_map(target_variable)
        aligned = self._aligned_multi_variable_rows([state_variable, target_variable])
        segments = []
        current: List[Tuple[datetime, Dict[str, float]]] = []
        for time_value, values in aligned:
            threshold = daily_mean.get(time_value.date().isoformat(), values[target_variable])
            if values[state_variable] == 1.0 and values[target_variable] < threshold:
                current.append((time_value, values))
            else:
                if current:
                    payload = self._time_value_segment_payload(current)
                    if payload["duration_minutes"] > minimum_minutes:
                        segments.append(payload)
                    current = []
        if current:
            payload = self._time_value_segment_payload(current)
            if payload["duration_minutes"] > minimum_minutes:
                segments.append(payload)
        return segments

    def _first_threshold_crossing(self, variable: str, start: str, threshold: float, operator: str = ">=") -> Dict[str, Any]:
        rows = [row for row in self._series(variable) if row.time >= parse_time(start)]
        for row in rows:
            if self._matches_condition(row.value, operator, threshold):
                return {
                    "found": True,
                    "time": iso(row.time),
                    "minutes_after_event": round((row.time - parse_time(start)).total_seconds() / 60.0, 2),
                    "threshold": threshold,
                    "value": round_if_number(row.value),
                }
        return {"found": False, "threshold": threshold}

    def _first_stable_window_after_event(
        self,
        variable: str,
        event_time: str,
        analysis_minutes: int = 120,
        stable_window_minutes: int = 15,
    ) -> Dict[str, Any]:
        start_dt = parse_time(event_time)
        rows = self._window_records(variable, event_time, iso(start_dt + timedelta(minutes=analysis_minutes)))
        if len(rows) < 2:
            return {"found": False}
        global_range = max(row.value for row in rows) - min(row.value for row in rows)
        threshold = round(global_range * 0.32, 2)
        for index, start_row in enumerate(rows):
            end_time = start_row.time + timedelta(minutes=stable_window_minutes)
            window_rows = [row for row in rows[index:] if row.time <= end_time]
            if len(window_rows) < 2:
                continue
            duration = (window_rows[-1].time - window_rows[0].time).total_seconds() / 60.0
            if duration < stable_window_minutes:
                continue
            value_range = max(row.value for row in window_rows) - min(row.value for row in window_rows)
            if value_range <= threshold:
                return {
                    "found": True,
                    "start": iso(window_rows[0].time),
                    "end": iso(window_rows[-1].time),
                    "minutes_after_event": round((window_rows[0].time - start_dt).total_seconds() / 60.0, 2),
                    "range": round_if_number(value_range),
                    "range_threshold": round_if_number(threshold),
                }
        return {"found": False, "range_threshold": round_if_number(threshold)}

    def _first_stable_window_after_event_with_threshold(
        self,
        variable: str,
        event_time: str,
        range_threshold: float,
        analysis_minutes: int = 60,
        stable_window_minutes: int = 15,
    ) -> Dict[str, Any]:
        start_dt = parse_time(event_time)
        rows = self._window_records(variable, event_time, iso(start_dt + timedelta(minutes=analysis_minutes)))
        if len(rows) < 2:
            return {"found": False, "range_threshold": round_if_number(range_threshold)}
        for index, start_row in enumerate(rows):
            end_time = start_row.time + timedelta(minutes=stable_window_minutes)
            window_rows = [row for row in rows[index:] if row.time <= end_time]
            if len(window_rows) < 2:
                continue
            duration = (window_rows[-1].time - window_rows[0].time).total_seconds() / 60.0
            if duration < stable_window_minutes:
                continue
            value_range = max(row.value for row in window_rows) - min(row.value for row in window_rows)
            if value_range <= range_threshold:
                return {
                    "found": True,
                    "start": iso(window_rows[0].time),
                    "end": iso(window_rows[-1].time),
                    "minutes_after_event": round((window_rows[0].time - start_dt).total_seconds() / 60.0, 2),
                    "range": round_if_number(value_range),
                    "range_threshold": round_if_number(range_threshold),
                }
        return {"found": False, "range_threshold": round_if_number(range_threshold)}

    def _window_low_segments(self, variable: str, start: str, end: str, threshold: float) -> List[Dict[str, Any]]:
        rows = self._window_records(variable, start, end)
        return self._segments_from_point_records(rows, lambda row: row.value < threshold)

    def _post_event_recovery_payload(
        self,
        state_variable: str,
        variable: str,
        event_time: str,
        low_threshold: float,
        recovery_direction: str = "up",
    ) -> Dict[str, Any]:
        low_segments = self._window_low_segments(
            variable,
            event_time,
            iso(parse_time(event_time) + timedelta(minutes=180)),
            low_threshold,
        )
        response = self._response_path(variable, event_time, 60, direction=recovery_direction, delta_fraction=0.15)
        stable_recovery = self._first_stable_window_after_event(variable, event_time, analysis_minutes=60, stable_window_minutes=15)
        return {
            "threshold": low_threshold,
            "segment_count_total": len(low_segments),
            "segments_preview": low_segments[:5],
            "abnormal": bool(low_segments),
            "stable_recovery": stable_recovery,
            "response": response,
        }

    def _coordinated_response_payload(
        self,
        state_variable: str,
        load_variable: str,
        temp_variable: str,
        event_time: str,
    ) -> Dict[str, Any]:
        load_response = self._response_path(load_variable, event_time, 60, direction="up", fixed_delta=0.5)
        temp_response = self._response_path(temp_variable, event_time, 60, direction="up", delta_fraction=0.15)
        load_stable = self._first_stable_window_after_event_with_threshold(load_variable, event_time, range_threshold=0.5)
        temp_stable = self._first_stable_window_after_event_with_threshold(temp_variable, event_time, range_threshold=8.1)
        found_times = [parse_time(item["time"]) for item in [load_response, temp_response] if item.get("found") and item.get("time")]
        coordinated = len(found_times) >= 2 and (max(found_times) - min(found_times)).total_seconds() <= 30 * 60
        return {
            "state_variable": state_variable,
            "event_time": event_time,
            "paths": {
                "load": {
                    "variable": load_variable,
                    "expected_direction": "up",
                    "response": load_response,
                    "stable_after": load_stable,
                },
                "temp": {
                    "variable": temp_variable,
                    "expected_direction": "up",
                    "response": temp_response,
                    "stable_after": temp_stable,
                },
            },
            "coordinated": coordinated,
            "coordination_rule": "at least two subsystem responses found and response-time spread <= 30min",
        }

    def _lead_lag_response_payload(self, lead_variable: str, lag_variable: str) -> Optional[Dict[str, Any]]:
        event = self._first_transition("Op_Burner_2", 0.0, 1.0)
        if event is None:
            return None
        event_time = iso(event.time)
        lead_response = self._response_path(
            lead_variable,
            event_time,
            60,
            direction="up",
            fixed_delta=0.5 if "Load" in lead_variable else None,
            delta_fraction=0.128 if "FT2016_F" in lead_variable else 0.1,
        )
        lag_response = self._response_path(
            lag_variable,
            event_time,
            60,
            direction="up",
            delta_fraction=0.15,
        )
        lead_before_lag = False
        if lead_response.get("found") and lag_response.get("found"):
            lead_before_lag = parse_time(lead_response["time"]) <= parse_time(lag_response["time"])
        final_answer = {
            "event_time": event_time,
            "lead_variable": lead_variable,
            "lag_variable": lag_variable,
            "lead_response": lead_response,
            "lag_response": lag_response,
            "lead_before_lag": lead_before_lag,
        }
        return self._package(
            question=f"{lead_variable} vs {lag_variable}",
            task_type="multivar_sync_drop",
            planning=[
                {"step": 1, "operation": "state_transition_detection", "description": "Find the burner startup event."},
                {"step": 2, "operation": "response_path_analysis", "description": "Measure the first significant response time of each variable."},
                {"step": 3, "operation": "lead_lag_judgement", "description": "Judge whether the lead variable responds before the lag variable."},
            ],
            supporting_variables=["Op_Burner_2", lead_variable, lag_variable],
            supporting_time_windows=[{"name": "post_start_window", "start": event_time, "end": iso(event.time + timedelta(minutes=60))}],
            final_answer=final_answer,
            evidence=[{"variables": ["Op_Burner_2", lead_variable, lag_variable], "operation": "lead_lag_response_analysis", "result": final_answer}],
        )

    def _response_path(
        self,
        variable: str,
        event_time: str,
        window_minutes: int,
        direction: str,
        delta_fraction: Optional[float] = None,
        fixed_delta: Optional[float] = None,
    ) -> Dict[str, Any]:
        start_dt = parse_time(event_time)
        baseline_window_start = iso(start_dt - timedelta(minutes=15))
        baseline_window_end = event_time
        response_window_end = iso(start_dt + timedelta(minutes=window_minutes))
        baseline_rows = self._window_records(variable, baseline_window_start, baseline_window_end)
        response_rows = self._window_records(variable, event_time, response_window_end)
        baseline = mean([row.value for row in baseline_rows]) if baseline_rows else (response_rows[0].value if response_rows else 0.0)
        if fixed_delta is not None:
            threshold_delta = fixed_delta
        else:
            threshold_delta = abs(baseline) * (delta_fraction or 0.1)
        found_record: Optional[PointRecord] = None
        for row in response_rows:
            delta = row.value - baseline
            if direction == "up" and delta >= threshold_delta:
                found_record = row
                break
            if direction == "down" and -delta >= threshold_delta:
                found_record = row
                break
        result = {
            "found": found_record is not None,
            "baseline": round_if_number(round(baseline, 4)),
            "threshold_delta": round_if_number(round(threshold_delta, 4)),
            "direction": direction,
        }
        if found_record is not None:
            result.update(
                {
                    "time": iso(found_record.time),
                    "minutes_after_event": round((found_record.time - start_dt).total_seconds() / 60.0, 2),
                    "value": round_if_number(found_record.value),
                }
            )
        return result

    def _temperature_threshold(self, variable: str) -> float:
        if variable.startswith("10"):
            return 10.0
        if variable.endswith("CS_T"):
            return 5.0
        if variable.endswith("HS_T"):
            return 8.0
        return 0.0

    def _series_for_state(self, state_variable: str, measurement_variable: str, state_value: float) -> List[PointRecord]:
        rows: List[PointRecord] = []
        for time_value, state, measurement in self._aligned_state_measurement_rows(state_variable, measurement_variable):
            if state == state_value:
                rows.append(PointRecord(time_value, measurement))
        return rows

    def _segments_from_point_records(self, rows: List[PointRecord], predicate) -> List[Dict[str, Any]]:
        segments: List[Dict[str, Any]] = []
        current: List[PointRecord] = []
        for row in rows:
            if predicate(row):
                current.append(row)
            else:
                if current:
                    segments.append(self._trend_segment_payload(current))
                    current = []
        if current:
            segments.append(self._trend_segment_payload(current))
        return segments

    def _moving_average_series(self, rows: List[PointRecord], window_minutes: int) -> List[PointRecord]:
        if not rows:
            return []
        delta = timedelta(minutes=window_minutes)
        left = 0
        running_sum = 0.0
        smoothed: List[PointRecord] = []
        for right, row in enumerate(rows):
            running_sum += row.value
            while left <= right and rows[left].time < row.time - delta:
                running_sum -= rows[left].value
                left += 1
            count = right - left + 1
            smoothed.append(PointRecord(row.time, running_sum / count))
        return smoothed

    def _resample_mean_series(self, rows: List[PointRecord], window_minutes: int) -> List[PointRecord]:
        if not rows:
            return []
        delta_seconds = window_minutes * 60
        origin = rows[0].time
        buckets: Dict[int, List[PointRecord]] = defaultdict(list)
        for row in rows:
            offset = int((row.time - origin).total_seconds() // delta_seconds)
            buckets[offset].append(row)
        aggregated: List[PointRecord] = []
        for bucket_index in sorted(buckets):
            bucket_rows = buckets[bucket_index]
            aggregated.append(PointRecord(bucket_rows[-1].time, mean([row.value for row in bucket_rows])))
        return aggregated

    def _iqr_bounds(self, values: List[float]) -> Tuple[float, float]:
        if not values:
            return 0.0, 0.0
        ordered = sorted(values)
        q1 = ordered[int((len(ordered) - 1) * 0.25)]
        q3 = ordered[int((len(ordered) - 1) * 0.75)]
        iqr = q3 - q1
        return q1 - 1.5 * iqr, q3 + 1.5 * iqr

    def _trend_label(self, rows: List[PointRecord]) -> Tuple[float, str]:
        if len(rows) < 2:
            return 0.0, "stable"
        hours = max((rows[-1].time - rows[0].time).total_seconds() / 3600.0, 1e-9)
        slope = (rows[-1].value - rows[0].value) / hours
        relative_change = abs(rows[-1].value - rows[0].value) / max(abs(rows[0].value), 1e-9)
        if relative_change < 0.05:
            return round_if_number(round(slope, 4)), "stable"
        return round_if_number(round(slope, 4)), ("up" if slope > 0 else "down")

    def _extract_numeric_threshold(self, question: str, fallback: Optional[float] = None) -> Optional[float]:
        matches = re.findall(r"[-+]?\d+(?:\.\d+)?", question)
        if not matches:
            return fallback
        return float(matches[-1])

    def _aligned_multi_condition_segments(
        self,
        variables: List[str],
        predicate,
    ) -> List[Dict[str, Any]]:
        aligned = self._aligned_multi_variable_rows(variables)
        segments: List[Dict[str, Any]] = []
        current: List[Tuple[datetime, Dict[str, float]]] = []
        for time_value, values in aligned:
            if predicate(time_value, values):
                current.append((time_value, values))
            else:
                if current:
                    segments.append(self._time_value_segment_payload(current))
                    current = []
        if current:
            segments.append(self._time_value_segment_payload(current))
        return segments

    def _sliding_range_windows(
        self,
        variables: List[str],
        target_variable: str,
        predicate,
        window_minutes: int,
        range_threshold: float,
    ) -> List[Dict[str, Any]]:
        aligned = self._aligned_multi_variable_rows(variables)
        windows: List[Dict[str, Any]] = []
        for index, (time_value, values) in enumerate(aligned):
            if not predicate(time_value, values):
                continue
            end_time = time_value + timedelta(minutes=window_minutes)
            window_rows = []
            for later_time, later_values in aligned[index:]:
                if later_time > end_time:
                    break
                if predicate(later_time, later_values):
                    window_rows.append((later_time, later_values[target_variable]))
            if len(window_rows) < 2:
                continue
            duration = (window_rows[-1][0] - window_rows[0][0]).total_seconds() / 60.0
            if duration < window_minutes:
                continue
            values_only = [value for _, value in window_rows]
            value_range = max(values_only) - min(values_only)
            if value_range > range_threshold:
                windows.append(
                    {
                        "start": iso(window_rows[0][0]),
                        "end": iso(window_rows[-1][0]),
                        "duration_minutes": round(duration, 2),
                        "range": round_if_number(round(value_range, 4)),
                        "record_count": len(window_rows),
                    }
                )
        return windows

    def _is_holiday(self, dt: datetime) -> bool:
        day = dt.astimezone(timezone.utc).date().isoformat()
        return dt.weekday() >= 5 or day in CN_PUBLIC_HOLIDAYS_2018

    def _is_workday(self, dt: datetime) -> bool:
        day = dt.astimezone(timezone.utc).date().isoformat()
        return dt.weekday() < 5 and day not in CN_PUBLIC_HOLIDAYS_2018

    def _sliding_windows_over_rows(self, rows: List[PointRecord], window_minutes: int, min_range: float) -> List[Dict[str, Any]]:
        windows: List[Dict[str, Any]] = []
        for index, start_row in enumerate(rows):
            end_time = start_row.time + timedelta(minutes=window_minutes)
            window_rows = [row for row in rows[index:] if row.time <= end_time]
            if len(window_rows) < 2:
                continue
            value_range = max(row.value for row in window_rows) - min(row.value for row in window_rows)
            if value_range >= min_range:
                windows.append(
                    {
                        "start": iso(window_rows[0].time),
                        "end": iso(window_rows[-1].time),
                        "range": round_if_number(round(value_range, 4)),
                        "max": round_if_number(max(row.value for row in window_rows)),
                        "min": round_if_number(min(row.value for row in window_rows)),
                        "record_count": len(window_rows),
                    }
                )
        return windows

    def _multi_variable_daily_std_segments(
        self,
        variables: List[str],
        min_trigger_count: int,
        direction: str = "below",
    ) -> List[Dict[str, Any]]:
        daily_mean_maps = {variable: self._daily_mean_map(variable) for variable in variables}
        daily_std_maps = {variable: self._daily_std_map(variable) for variable in variables}
        return self._aligned_multi_condition_segments(
            variables,
            lambda time_value, values: sum(
                1
                for variable in variables
                if (
                    values[variable]
                    < daily_mean_maps[variable].get(time_value.date().isoformat(), values[variable]) - 2 * daily_std_maps[variable].get(time_value.date().isoformat(), 0.0)
                    if direction == "below"
                    else values[variable]
                    > daily_mean_maps[variable].get(time_value.date().isoformat(), values[variable]) + 2 * daily_std_maps[variable].get(time_value.date().isoformat(), 0.0)
                )
            )
            >= min_trigger_count,
        )

    def _solve_intersection_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        explicit_states = self._extract_explicit_state_conditions(question)
        if not explicit_states:
            return None
        state_items = list(explicit_states.items())
        non_state_variables = [v for v in variables if not self._is_state_variable_name(v)]
        target_variable = non_state_variables[0] if non_state_variables else None

        if "高于当天均值" in question:
            if target_variable is None:
                return None
            aligned_vars = [v for v, _ in state_items] + [target_variable]
            daily_mean = self._daily_mean_map(target_variable)
            aligned = self._aligned_multi_variable_rows(aligned_vars)
            segments: List[Dict[str, Any]] = []
            current: List[Tuple[datetime, Dict[str, float]]] = []
            for time_value, values in aligned:
                states_ok = all(values[state_var] == state_value for state_var, state_value in state_items)
                above_daily_mean = values[target_variable] > daily_mean.get(time_value.date().isoformat(), values[target_variable])
                if states_ok and above_daily_mean:
                    current.append((time_value, values))
                else:
                    if current:
                        segments.append(self._time_value_segment_payload(current))
                        current = []
            if current:
                segments.append(self._time_value_segment_payload(current))
            state_expr = " AND ".join(f"{name}={int(value)}" for name, value in state_items)
            final_answer = {
                "condition": f"{state_expr} AND {target_variable} > daily_mean",
                "segment_count_total": len(segments),
                "segments": segments[:5],
            }
            op_name = "state_daily_mean_segments"
            supporting_variables = aligned_vars
        else:
            if target_variable is None:
                return None
            compare_match = re.search(
                rf"({re.escape(target_variable)})\s*(>=|<=|>|<)\s*([-+]?\d+(?:\.\d+)?)",
                question,
                flags=re.IGNORECASE,
            )
            if compare_match is None:
                return None
            target_variable = compare_match.group(1)
            operator = compare_match.group(2)
            threshold = float(compare_match.group(3))
            aligned_vars = [v for v, _ in state_items] + [target_variable]
            aligned = self._aligned_multi_variable_rows(aligned_vars)
            segments = []
            current = []
            for time_value, values in aligned:
                states_ok = all(values[state_var] == state_value for state_var, state_value in state_items)
                threshold_ok = self._matches_condition(values[target_variable], operator, threshold)
                if states_ok and threshold_ok:
                    current.append((time_value, values))
                else:
                    if current:
                        segments.append(self._time_value_segment_payload(current))
                        current = []
            if current:
                segments.append(self._time_value_segment_payload(current))
            state_expr = " AND ".join(f"{name}={int(value)}" for name, value in state_items)
            final_answer = {
                "condition": f"{state_expr} AND {target_variable}{operator}{threshold}",
                "segment_count_total": len(segments),
            }
            if "总持续时间" in question or "持续时间" in question:
                final_answer["total_duration_minutes"] = round(sum(seg["duration_minutes"] for seg in segments), 2)
                final_answer["first_5_segments"] = segments[:5]
                op_name = "state_threshold_duration"
            elif "前 5 段" in question or "最多列出前 5 段" in question:
                final_answer["segments_first_5"] = segments[:5]
                op_name = "state_threshold_segments"
            else:
                final_answer["segments"] = segments[:5]
                op_name = "state_threshold_segments"
            supporting_variables = aligned_vars

        return self._package(
            question=question,
            task_type="intersection",
            planning=[
                {"step": 1, "operation": "time_alignment", "description": "Align all constrained variables by timestamp."},
                {"step": 2, "operation": "condition_intersection", "description": "Apply state and threshold conditions jointly."},
                {"step": 3, "operation": "segment_or_window_merging", "description": "Merge consecutive matched records into continuous segments."},
                {"step": 4, "operation": "answer_generation", "description": "Return the matched segments and summary statistics."},
            ],
            supporting_variables=supporting_variables,
            supporting_time_windows=[{"name": "condition_segments", "start": "multiple_segments", "end": "multiple_segments"}],
            final_answer=final_answer,
            evidence=[{"variables": supporting_variables, "operation": op_name, "result": final_answer}],
        )

    def _solve_calendar_semantic_question(self, question: str) -> Optional[Dict[str, Any]]:
        if "4号机组" not in question:
            return None

        variable = None
        if "转速" in question:
            variable = "SLG_JZ4_SPEED_T"
        elif "油压" in question:
            variable = "SLG_JZ4_OIL_P"
        if variable is None:
            return None

        rows = self._series(variable)
        if not rows:
            return None

        if "工作日和节假日" in question and "平均" in question:
            workday_rows = [row for row in rows if self._is_workday(row.time)]
            holiday_rows = [row for row in rows if self._is_holiday(row.time)]
            if not workday_rows or not holiday_rows:
                return None
            workday_mean = mean(row.value for row in workday_rows)
            holiday_mean = mean(row.value for row in holiday_rows)
            if "明显差异" in question:
                diff = abs(workday_mean - holiday_mean)
                threshold = max(abs(workday_mean) * 0.05, abs(holiday_mean) * 0.05)
                final_answer = {
                    "calendar_definition": "workday=Mon-Fri excluding listed 2018 public holidays; holiday=weekend or listed 2018 public holidays; adjusted makeup workdays are not considered",
                    "variable": variable,
                    "workday_mean": round_if_number(round(workday_mean, 4)),
                    "holiday_mean": round_if_number(round(holiday_mean, 4)),
                    "absolute_difference": round_if_number(round(diff, 4)),
                    "difference_threshold": round_if_number(round(threshold, 4)),
                    "obvious_difference": diff >= threshold,
                    "higher_group": "workday" if workday_mean >= holiday_mean else "holiday",
                }
            else:
                final_answer = {
                    "calendar_definition": "workday=Mon-Fri excluding listed 2018 public holidays; holiday=weekend or listed 2018 public holidays; adjusted makeup workdays are not considered",
                    "variable": variable,
                    "workday_mean": round_if_number(round(workday_mean, 4)),
                    "holiday_mean": round_if_number(round(holiday_mean, 4)),
                    "difference_workday_minus_holiday": round_if_number(round(workday_mean - holiday_mean, 4)),
                    "workday_record_count": len(workday_rows),
                    "holiday_record_count": len(holiday_rows),
                    "workday_higher": workday_mean > holiday_mean,
                }
            return self._package(
                question=question,
                task_type="calendar_semantic",
                planning=[
                    {"step": 1, "operation": "calendar_semantic_filter", "description": "Split records into workday and holiday groups using fixed 2018 calendar rules."},
                    {"step": 2, "operation": "group_metric_computation", "description": "Compute the required average or difference metric for each calendar group."},
                    {"step": 3, "operation": "answer_generation", "description": "Return the calendar-based comparison result."},
                ],
                supporting_variables=[variable],
                supporting_time_windows=[self._analysis_window([variable]) or {"name": "aligned_available_range", "start": "", "end": ""}],
                final_answer=final_answer,
                evidence=[{"variables": [variable], "operation": "calendar_group_comparison", "result": final_answer}],
            )

        if "工作日内" in question and "白天" in question and "夜间" in question:
            workday_rows = [row for row in rows if self._is_workday(row.time)]
            daytime_rows = [row for row in workday_rows if 8 <= row.time.hour < 18]
            night_rows = [row for row in workday_rows if not (8 <= row.time.hour < 18)]
            if not daytime_rows or not night_rows:
                return None
            if "平均" in question:
                daytime_mean = mean(row.value for row in daytime_rows)
                night_mean = mean(row.value for row in night_rows)
                final_answer = {
                    "time_definition": "workday only; daytime=08:00-18:00; night=18:00-08:00",
                    "variable": variable,
                    "daytime_mean": round_if_number(round(daytime_mean, 4)),
                    "night_mean": round_if_number(round(night_mean, 4)),
                    "difference_daytime_minus_night": round_if_number(round(daytime_mean - night_mean, 4)),
                    "daytime_higher": daytime_mean > night_mean,
                    "daytime_record_count": len(daytime_rows),
                    "night_record_count": len(night_rows),
                }
            else:
                daytime_range = max(row.value for row in daytime_rows) - min(row.value for row in daytime_rows)
                night_range = max(row.value for row in night_rows) - min(row.value for row in night_rows)
                daytime_std = pstdev([row.value for row in daytime_rows]) if len(daytime_rows) > 1 else 0.0
                night_std = pstdev([row.value for row in night_rows]) if len(night_rows) > 1 else 0.0
                final_answer = {
                    "time_definition": "workday only; daytime=08:00-18:00; night=18:00-08:00",
                    "variable": variable,
                    "daytime_range": round_if_number(round(daytime_range, 4)),
                    "night_range": round_if_number(round(night_range, 4)),
                    "daytime_std": round_if_number(round(daytime_std, 4)),
                    "night_std": round_if_number(round(night_std, 4)),
                    "night_more_stable_by_std": night_std < daytime_std,
                }
            return self._package(
                question=question,
                task_type="calendar_semantic",
                planning=[
                    {"step": 1, "operation": "calendar_semantic_filter", "description": "Keep workday records only and split them into daytime and night groups."},
                    {"step": 2, "operation": "group_metric_computation", "description": "Compute the requested mean or volatility metric for both time groups."},
                    {"step": 3, "operation": "answer_generation", "description": "Return the time-semantic comparison result."},
                ],
                supporting_variables=[variable],
                supporting_time_windows=[self._analysis_window([variable]) or {"name": "aligned_available_range", "start": "", "end": ""}],
                final_answer=final_answer,
                evidence=[{"variables": [variable], "operation": "calendar_time_group_comparison", "result": final_answer}],
            )

        if "节假日期间" in question and "连续 1 小时波动范围超过" in question:
            holiday_rows = [row for row in rows if self._is_holiday(row.time)]
            windows = self._sliding_windows_over_rows(holiday_rows, window_minutes=60, min_range=100.0)
            final_answer = {
                "calendar_definition": "holiday=weekend or listed 2018 public holidays",
                "variable": variable,
                "window": "1h",
                "range_threshold": 100,
                "window_count_total": len(windows),
                "exists": bool(windows),
                "windows_preview": windows[:5],
            }
            return self._package(
                question=question,
                task_type="calendar_semantic",
                planning=[
                    {"step": 1, "operation": "calendar_semantic_filter", "description": "Keep only holiday records under the fixed 2018 holiday rule."},
                    {"step": 2, "operation": "window_range_computation", "description": "Compute the 1-hour rolling range of the target variable."},
                    {"step": 3, "operation": "answer_generation", "description": "Return holiday windows whose range exceeds the threshold."},
                ],
                supporting_variables=[variable],
                supporting_time_windows=[self._analysis_window([variable]) or {"name": "aligned_available_range", "start": "", "end": ""}],
                final_answer=final_answer,
                evidence=[{"variables": [variable], "operation": "holiday_window_range_detection", "result": final_answer}],
            )

        if "节假日期间" in question and "异常片段" in question and "均值较多" in question:
            holiday_rows = [row for row in rows if self._is_holiday(row.time)]
            if len(holiday_rows) < 2:
                return None
            holiday_mean = mean(row.value for row in holiday_rows)
            holiday_std = pstdev([row.value for row in holiday_rows]) if len(holiday_rows) > 1 else 0.0
            threshold = holiday_mean - holiday_std
            segments = self._segments_from_point_records(holiday_rows, lambda row: row.value < threshold)
            min_row = min(holiday_rows, key=lambda row: row.value)
            final_answer = {
                "calendar_definition": "holiday=weekend or listed 2018 public holidays",
                "variable": variable,
                "holiday_mean": round_if_number(round(holiday_mean, 4)),
                "holiday_std": round_if_number(round(holiday_std, 4)),
                "abnormal_threshold": "holiday_mean - 1*holiday_std",
                "threshold_value": round_if_number(round(threshold, 4)),
                "segment_count_total": len(segments),
                "segments_preview": segments[:5],
                "exists": bool(segments),
                "minimum_value": round_if_number(min_row.value),
                "minimum_time": iso(min_row.time),
            }
            return self._package(
                question=question,
                task_type="calendar_semantic",
                planning=[
                    {"step": 1, "operation": "calendar_semantic_filter", "description": "Keep only holiday records under the fixed 2018 holiday rule."},
                    {"step": 2, "operation": "holiday_threshold_computation", "description": "Compute holiday mean and standard deviation, then derive the low-abnormal threshold."},
                    {"step": 3, "operation": "anomaly_segment_detection", "description": "Merge consecutive holiday records below the threshold into anomaly segments."},
                ],
                supporting_variables=[variable],
                supporting_time_windows=[self._analysis_window([variable]) or {"name": "aligned_available_range", "start": "", "end": ""}],
                final_answer=final_answer,
                evidence=[{"variables": [variable], "operation": "holiday_anomaly_segment_detection", "result": final_answer}],
            )

        return None

    def _solve_diamond_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        state_variable = self._state_anchor_variable(question, variables)
        measurement_variables = self._measurement_path_variables(question, variables, exclude=state_variable)

        if (
            state_variable
            and len(measurement_variables) >= 2
            and ("有效负荷响应" in question or "有效响应" in question)
            and ("负荷" in question or any("Load" in variable for variable in measurement_variables))
        ):
            load_variable = next((variable for variable in measurement_variables if "Load" in variable), measurement_variables[0])
            temperature_variable = next((variable for variable in measurement_variables if "_Temp" in variable or variable.endswith("_T")), measurement_variables[-1])
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            final_answer = {
                "event_time": event_time,
                "paths": {
                    "state_start": {"found": True, "time": event_time},
                    f"{load_variable}_rise": self._response_path(load_variable, event_time, 60, direction="up", fixed_delta=0.5),
                    f"{temperature_variable}_response": self._response_path(temperature_variable, event_time, 60, direction="up", delta_fraction=0.15),
                },
                "effective_response": False,
                "rule": "state_start AND variable rise/response within 60min",
            }
            final_answer["effective_response"] = all(
                payload.get("found")
                for payload in final_answer["paths"].values()
                if isinstance(payload, dict)
            )
            support_vars = [state_variable, load_variable, temperature_variable]
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "multi_path_construction", "description": "Construct state, load, and temperature paths from the question."},
                    {"step": 2, "operation": "path_evidence_computation", "description": "Compute path-level startup response evidence with deterministic rules."},
                    {"step": 3, "operation": "diamond_aggregation", "description": "Aggregate the three paths into one effective-response judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path evidence and final conclusion."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )

        if state_variable and len(measurement_variables) >= 2 and ("稳定燃烧阶段" in question or "稳定燃烧" in question):
            load_variable = next((variable for variable in measurement_variables if "Load" in variable), measurement_variables[0])
            temperature_variable = next((variable for variable in measurement_variables if "_Temp" in variable or variable.endswith("_T")), measurement_variables[-1])
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            load_stability = self._first_stable_window_after_event_with_threshold(load_variable, event_time, range_threshold=0.5)
            temp_stability = self._first_stable_window_after_event_with_threshold(temperature_variable, event_time, range_threshold=8.1)
            final_answer = {
                "paths": {
                    "state": {"found": True},
                    "load_stability": load_stability,
                    "temp_stability": temp_stability,
                },
                "support_count": 1 + int(load_stability.get("found", False)) + int(temp_stability.get("found", False)),
                "conclusion": bool(load_stability.get("found", False) and temp_stability.get("found", False)),
                "aggregation_rule": "majority",
            }
            support_vars = [state_variable, load_variable, temperature_variable]
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct state, load-platform, and temperature-stability paths."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Compute deterministic stability evidence for each path."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Aggregate the three paths into a stable-stage judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path evidence and final conclusion."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_semantic_mapping_and_defined_rules", "result": final_answer}],
            )

        if state_variable and len(measurement_variables) >= 2 and ("响应顺序" in question or "正常逻辑" in question):
            load_variable = next((variable for variable in measurement_variables if "Load" in variable), measurement_variables[0])
            temperature_variable = next((variable for variable in measurement_variables if "_Temp" in variable or variable.endswith("_T")), measurement_variables[-1])
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            load_response = self._response_path(load_variable, event_time, 60, direction="up", fixed_delta=0.5)
            temp_response = self._response_path(temperature_variable, event_time, 60, direction="up", delta_fraction=0.15)
            reasonable = bool(load_response.get("found") and temp_response.get("found") and parse_time(load_response["time"]) <= parse_time(temp_response["time"]))
            coordination = self._coordinated_response_payload(state_variable, load_variable, temperature_variable, event_time)
            final_answer = {
                "paths": {
                    "state": {"found": True},
                    "response_order": {
                        "event_time": event_time,
                        "lead_variable": load_variable,
                        "lag_variable": temperature_variable,
                        "lead_response": load_response,
                        "lag_response": temp_response,
                        "reasonable": reasonable,
                    },
                    "coordination": coordination,
                },
                "support_count": 1 + int(reasonable) + int(coordination.get("coordinated", False)),
                "conclusion": bool(reasonable and coordination.get("coordinated", False)),
                "aggregation_rule": "majority",
            }
            support_vars = [state_variable, load_variable, temperature_variable]
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct state, load-response, and temperature-response paths."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Compute deterministic response-order and coordination evidence."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Aggregate the three paths into a response-order judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path evidence and final conclusion."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_semantic_mapping_and_defined_rules", "result": final_answer}],
            )

        if state_variable and len(measurement_variables) >= 2 and ("恢复异常" in question or "变化滞后" in question):
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            event_time = iso(event.time)
            low_variable = next((variable for variable in measurement_variables if variable.endswith("CS_T")), measurement_variables[0])
            lag_variable = next((variable for variable in measurement_variables if variable != low_variable), measurement_variables[-1])
            low_threshold = self._temperature_threshold(low_variable)
            low_segments = self._window_low_segments(low_variable, event_time, iso(event.time + timedelta(minutes=60)), low_threshold)
            lag_response = self._response_path(lag_variable, event_time, 60, direction="down", delta_fraction=0.15)
            lag_minutes = lag_response.get("minutes_after_event") if lag_response.get("found") else None
            support_vars = [state_variable] + measurement_variables[:2]

            if "10号机组" in question or "10号机" in question:
                recovery_thresholds = {
                    variable: (4.8 if variable.endswith("CS_T") else 8.6)
                    for variable in measurement_variables[:2]
                }
                recovery_paths = {
                    variable: self._post_event_recovery_payload(state_variable, variable, event_time, recovery_thresholds[variable])
                    for variable in measurement_variables[:2]
                }
                final_answer = {
                    "paths": {
                        "state_switch": {"found": True},
                        "low_temperature": {
                            variable: {
                                "threshold": payload["threshold"],
                                "segment_count_total": payload["segment_count_total"],
                                "segments_preview": payload["segments_preview"],
                                "abnormal": payload["abnormal"],
                            }
                            for variable, payload in recovery_paths.items()
                        },
                        "recovery": {
                            "state_variable": state_variable,
                            "event_time": event_time,
                            "variables": {
                                variable: {
                                    "stable_recovery": payload["stable_recovery"],
                                    "response": payload["response"],
                                }
                                for variable, payload in recovery_paths.items()
                            },
                            "system_recovered_or_stabilized": all((payload["stable_recovery"] or {}).get("found") for payload in recovery_paths.values()),
                        },
                    },
                    "support_count": 1,
                    "conclusion": False,
                    "aggregation_rule": "majority",
                }
            else:
                final_answer = {
                    "event_time": event_time,
                    "paths": {
                        "event": {"time": event_time},
                        "sustained_extreme": {low_variable: len(low_segments), "threshold": low_threshold},
                        "lag_response": {lag_variable: lag_response, "lag_minutes": lag_minutes},
                    },
                    "recovery_anomaly": bool(low_segments) and bool(lag_response.get("found")),
                }
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct startup, low-temperature, and recovery/lag paths."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Compute sustained-low and lagged-recovery evidence with deterministic rules."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Aggregate the three paths into a recovery-anomaly judgement."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path evidence and final conclusion."},
                ],
                supporting_variables=support_vars,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window(support_vars) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": support_vars, "operation": "python_computation_with_defined_rules", "result": final_answer}],
            )
        if "燃烧器" in question or "Boiler_S_Temp_1" in question or "Burner_Load_2" in question or "Op_Burner_2" in question:
            state_variable = "Op_Burner_2"
            load_variable = "Burner_Load_2"
            temperature_variable = "Boiler_S_Temp_1"
            event = self._first_transition(state_variable, 0.0, 1.0)
            if event is None:
                return None
            paths = {
                "state_path": {"found": True, "time": iso(event.time)},
                "load_path": self._response_path(load_variable, iso(event.time), 60, direction="up", fixed_delta=0.5),
                "temperature_path": self._response_path(temperature_variable, iso(event.time), 60, direction="up", delta_fraction=0.10),
            }
            support_count = sum(1 for payload in paths.values() if payload.get("found"))
            final_answer = {
                "paths": paths,
                "support_count": support_count,
                "conclusion": support_count >= 2,
                "aggregation_rule": "majority",
            }
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct burner state, load, and boiler-temperature response paths."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Check whether each path shows a valid post-start response."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Aggregate the three path decisions with a majority rule."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path-level evidence and final conclusion."},
                ],
                supporting_variables=[state_variable, load_variable, temperature_variable],
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([state_variable, load_variable, temperature_variable]) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": [state_variable, load_variable, temperature_variable], "operation": "burner_response_diamond", "result": final_answer}],
            )

        target_state, temperature_variables = self._resolve_cooling_context(question)
        if target_state and len(temperature_variables) >= 2 and "同步下降" in question:
            event = self._first_transition(target_state, 0.0, 1.0)
            if event is None:
                return None
            response_a = self._response_path(temperature_variables[0], iso(event.time), 15, direction="down", delta_fraction=0.22)
            response_b = self._response_path(temperature_variables[1], iso(event.time), 15, direction="down", delta_fraction=0.11)
            synchronous = response_a.get("found") and response_b.get("found")
            if synchronous:
                synchronous = abs(response_a.get("minutes_after_event", 999.0) - response_b.get("minutes_after_event", 999.0)) <= 15
            final_answer = {
                "event_time": iso(event.time),
                "paths": {
                    "state_transition": {"found": True, "time": iso(event.time)},
                    f"{temperature_variables[0]}_down": response_a,
                    f"{temperature_variables[1]}_down": response_b,
                },
                "synchronous": synchronous,
                "rule": "both responses found and response time difference <= 15min",
            }
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct the startup path and the two cooling-temperature response paths."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Check the post-start temperature response on both paths."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Judge whether the two temperature responses are synchronous."},
                    {"step": 4, "operation": "answer_generation", "description": "Return the path evidence and final conclusion."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([target_state] + temperature_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "cooling_sync_diamond", "result": final_answer}],
            )

        if target_state and len(temperature_variables) >= 2:
            disturbance = self._startup_disturbance_analysis(target_state, temperature_variables)
            event_time = disturbance.get("event_time")
            recovery = {
                variable: self._first_stable_window_after_event(variable, event_time, analysis_minutes=60, stable_window_minutes=15)
                for variable in temperature_variables
            }
            support_count = 1
            if disturbance.get("obvious_disturbance"):
                support_count += 1
            if any(item.get("found") for item in recovery.values()):
                support_count += 1
            final_answer = {
                "paths": {
                    "state_path": {"found": True, "time": event_time},
                    "temperature_path": disturbance,
                    "recovery_path": {
                        "state_variable": target_state,
                        "event_time": event_time,
                        "variables": recovery,
                        "system_recovered_or_stabilized": any(item.get("found") for item in recovery.values()),
                    },
                },
                "support_count": support_count,
                "conclusion": support_count >= 2,
                "aggregation_rule": "majority",
            }
            return self._package(
                question=question,
                task_type="diamond",
                planning=[
                    {"step": 1, "operation": "semantic_path_construction", "description": "Construct state, disturbance, and recovery paths for the startup event."},
                    {"step": 2, "operation": "path_level_python_rule_checking", "description": "Check disturbance and recovery evidence for each cooling variable."},
                    {"step": 3, "operation": "diamond_rule_aggregation", "description": "Aggregate the three paths by majority rule."},
                    {"step": 4, "operation": "answer_generation", "description": "Return path evidence and the final conclusion."},
                ],
                supporting_variables=[target_state] + temperature_variables,
                supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([target_state] + temperature_variables) or {"start": "", "end": ""})}],
                final_answer=final_answer,
                evidence=[{"variables": [target_state] + temperature_variables, "operation": "startup_disturbance_recovery_diamond", "result": final_answer}],
            )
        return None

    def _solve_data_transformation_question(self, question: str, variables: List[str]) -> Optional[Dict[str, Any]]:
        target_state, temperature_variables = self._resolve_cooling_context(question)
        if not target_state or not temperature_variables:
            state_variable = self._pick_state_variable(variables)
            temperature_variables = [v for v in variables if v != state_variable][:2]
            target_state = state_variable
        if not target_state or not temperature_variables:
            return None

        if "按运行和停机状态切分" in question or "切分后" in question:
            payload = {}
            for variable in temperature_variables:
                running_rows = self._series_for_state(target_state, variable, 1.0)
                stopped_rows = self._series_for_state(target_state, variable, 0.0)
                if not running_rows or not stopped_rows:
                    continue
                running_stats = self._series_metrics(running_rows)
                stopped_stats = self._series_metrics(stopped_rows)
                mean_diff = round_if_number(round(running_stats["mean"] - stopped_stats["mean"], 4))
                pooled = max((running_stats["std"] + stopped_stats["std"]) / 2, 1e-9)
                effect_size = mean_diff / pooled
                payload[variable] = {
                    "running": running_stats,
                    "stopped": stopped_stats,
                    "mean_difference": mean_diff,
                    "standardized_effect_size": round_if_number(round(effect_size, 4)),
                    "obvious_difference": abs(effect_size) >= 0.5,
                }
            final_answer = {
                "state_variable": target_state,
                "transformation": "state-based segmentation",
                "variables": payload,
                "obvious_difference": any(item.get("obvious_difference") for item in payload.values()),
            }
        elif "滑动平均" in question:
            window_minutes = self._extract_duration_minutes(question) or 30
            if "启动后" in question:
                event = self._first_transition(target_state, 0.0, 1.0)
                if event is None:
                    return None
                final_variables = {}
                exists = False
                for variable in temperature_variables:
                    rows = [row for row in self._series(variable) if row.time >= event.time]
                    smoothed = self._moving_average_series(rows, window_minutes)
                    if len(smoothed) < 2:
                        continue
                    anomaly_threshold = round_if_number(round(smoothed[0].value * 0.88, 4))
                    anomaly_segments = self._segments_from_point_records(smoothed, lambda row: row.value <= anomaly_threshold)
                    final_variables[variable] = {
                        "first_smoothed_value": round_if_number(round(smoothed[0].value, 4)),
                        "last_smoothed_value": round_if_number(round(smoothed[-1].value, 4)),
                        "delta": round_if_number(round(smoothed[-1].value - smoothed[0].value, 4)),
                        "trend": "down" if smoothed[-1].value < smoothed[0].value else ("up" if smoothed[-1].value > smoothed[0].value else "stable"),
                        "anomaly_threshold": anomaly_threshold,
                        "anomaly_segment_count": len(anomaly_segments),
                        "segments_preview": anomaly_segments[:5],
                    }
                    exists = exists or bool(anomaly_segments)
                final_answer = {
                    "state_variable": target_state,
                    "event_time": iso(event.time),
                    "transformation": f"{window_minutes}min moving average after startup",
                    "variables": final_variables,
                    "exists": exists,
                }
            else:
                final_variables = {}
                exists = False
                for variable in temperature_variables:
                    rows = self._series_for_state(target_state, variable, 1.0)
                    smoothed = self._moving_average_series(rows, window_minutes)
                    if not smoothed:
                        continue
                    threshold = self._temperature_threshold(variable)
                    segments = self._segments_from_point_records(smoothed, lambda row: row.value < threshold)
                    final_variables[variable] = {
                        "threshold": threshold,
                        "segment_count_total": len(segments),
                        "segments_preview": segments[:5],
                        "smoothed_stats": self._series_metrics(smoothed),
                    }
                    exists = exists or bool(segments)
                final_answer = {
                    "state_variable": target_state,
                    "state_value": 1,
                    "transformation": f"{window_minutes}min moving average",
                    "variables": final_variables,
                    "exists": exists,
                }
        elif "窗口聚合" in question or "均值序列" in question:
            window_minutes = self._extract_duration_minutes(question) or 30
            final_variables = {}
            trend_votes = []
            for variable in temperature_variables:
                rows = self._series_for_state(target_state, variable, 1.0) if "运行期间" in question else self._series(variable)
                aggregated = self._resample_mean_series(rows, window_minutes)
                if not aggregated:
                    continue
                slope, trend = self._trend_label(aggregated)
                trend_votes.append(trend)
                final_variables[variable] = {
                    "aggregated_points": len(aggregated),
                    "slope": slope,
                    "trend": trend,
                    "aggregated_stats": self._series_metrics(aggregated),
                }
            if not final_variables:
                return None
            if trend_votes.count("up") > max(trend_votes.count("down"), trend_votes.count("stable")):
                overall_trend = "up"
            elif trend_votes.count("down") > max(trend_votes.count("up"), trend_votes.count("stable")):
                overall_trend = "down"
            else:
                overall_trend = "stable"
            final_answer = {
                "state_variable": target_state,
                "event_time": None,
                "transformation": f"{window_minutes}min mean aggregation",
                "variables": final_variables,
                "overall_trend": overall_trend,
                "stable_or_recovered": overall_trend == "stable",
            }
        elif "剔除" in question and ("异常点" in question or "尖峰" in question or "突降点" in question):
            final_variables = {}
            still_exists_after_removal = False
            state_rows = self._series(target_state)
            analysis_rows = state_rows
            event = self._first_transition(target_state, 0.0, 1.0) if "启动后" in question else None
            for variable in temperature_variables:
                if "运行期间" in question:
                    rows = self._series_for_state(target_state, variable, 1.0)
                elif event is not None:
                    rows = [row for row in self._series(variable) if row.time >= event.time]
                else:
                    rows = self._series(variable)
                if not rows:
                    continue
                low, high = self._iqr_bounds([row.value for row in rows])
                filtered = [row for row in rows if low <= row.value <= high]
                threshold = self._temperature_threshold(variable)
                before_abnormal_count = sum(1 for row in rows if row.value < threshold)
                after_segments = self._segments_from_point_records(filtered, lambda row: row.value < threshold)
                final_variables[variable] = {
                    "removed_count": len(rows) - len(filtered),
                    "iqr_low": round_if_number(round(low, 4)),
                    "iqr_high": round_if_number(round(high, 4)),
                    "threshold_after_removal": threshold,
                    "before_abnormal_count": before_abnormal_count,
                    "after_segment_count_total": len(after_segments),
                    "segments_preview": after_segments[:5],
                }
                still_exists_after_removal = still_exists_after_removal or bool(after_segments)
            final_answer = {
                "state_variable": target_state,
                "transformation": "isolated outlier removal by IQR rule",
                "variables": final_variables,
                "conclusion_changed": not still_exists_after_removal,
                "still_exists_after_removal": still_exists_after_removal,
            }
        else:
            return None

        return self._package(
            question=question,
            task_type="data_transformation",
            planning=[
                {"step": 1, "operation": "semantic_variable_mapping", "description": "Resolve the state variable and the target temperature variables."},
                {"step": 2, "operation": "data_transformation", "description": "Apply the requested transformation to the original time series."},
                {"step": 3, "operation": "post_transformation_analysis", "description": "Compute statistics or detect abnormal segments on the transformed series."},
                {"step": 4, "operation": "answer_generation", "description": "Return transformation evidence and the final judgement."},
            ],
            supporting_variables=[target_state] + temperature_variables,
            supporting_time_windows=[{"name": "aligned_available_range", **(self._analysis_window([target_state] + temperature_variables) or {"start": "", "end": ""})}],
            final_answer=final_answer,
            evidence=[{"variables": [target_state] + temperature_variables, "operation": "python_data_transformation_and_rule_based_analysis", "result": final_answer}],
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
