"""
Task-3 oriented question analysis and structured answer packaging.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass
class QuestionAnalysis:
    question: str
    task_type: str
    answer_mode: str
    preferred_table_family: str
    preferred_endpoints: List[str]
    explicit_variables: List[str]
    implicit_variables: List[str]
    resolved_variables: List[str]
    time_windows: List[Dict[str, str]]
    metrics: List[str]
    conditions: List[str]
    business_intent: List[str]
    planning: List[str]
    execution_blueprint: List[Dict[str, Any]]

    def to_context_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Task3Analyzer:
    TASK_TYPE_RULES = [
        ("anomaly", ["异常", "异常片段", "异常检测", "anomaly", "abnormal"]),
        ("trend", ["趋势", "持续", "连续", "上升", "下降", "trend"]),
        ("comparison", ["比较", "相比", "差值", "更高", "更低", "同时", "bridge", "chain", "intersection", "窗口"]),
        ("business_explanation", ["原因", "解释", "建议", "报告", "成本", "价格", "forecast", "business", "value"]),
        ("state_query", ["是否", "运行", "停机", "状态", "启动", "state", "running", "stopped"]),
        ("stat_query", ["最大值", "最小值", "平均值", "均值", "标准差", "极差", "max", "min", "mean", "avg", "std", "range"]),
    ]

    METRIC_RULES = [
        ("max", ["最大值", "max"]),
        ("min", ["最小值", "min"]),
        ("mean", ["平均值", "均值", "mean", "avg"]),
        ("std", ["标准差", "std"]),
        ("range", ["极差", "range"]),
        ("latest", ["最新", "最近", "latest", "当前"]),
        ("count", ["多少次", "次数", "count"]),
    ]

    TABLE_ROUTE = {
        "stat_query": ("point_telemetry_history", ["point_hourly", "latest"]),
        "state_query": ("run_state_history", ["latest", "point_hourly"]),
        "comparison": ("run_state_history + point_telemetry_history", ["point_hourly", "latest"]),
        "trend": ("point_telemetry_history", ["point_hourly", "anomalies"]),
        "anomaly": ("anomaly_results", ["anomalies", "point_hourly"]),
        "business_explanation": ("daily_reports_and_advice", ["daily_report", "advice", "energy_value", "prices"]),
        "query": ("point_telemetry_history", ["point_hourly", "summary"]),
    }

    IMPLICIT_VARIABLE_HINTS = [
        ("state_query", "JZ_Run"),
        ("comparison", "JZ_Run"),
        ("trend", "LDSCS_T"),
        ("anomaly", "LDSCS_T"),
    ]

    BUSINESS_RULES = ["原因", "解释", "建议", "报告", "成本", "价格", "forecast", "business", "value"]

    STARTUP_RESPONSE_KEYWORDS = ["启动后", "启停后", "响应", "有效响应", "形成响应"]
    STARTUP_WINDOW_MINUTES = 60

    @classmethod
    def analyze(cls, question: str) -> QuestionAnalysis:
        normalized = str(question or "").strip()
        task_type = cls._infer_task_type(normalized)
        answer_mode = cls._infer_answer_mode(task_type)
        preferred_table_family, preferred_endpoints = cls.TABLE_ROUTE.get(task_type, cls.TABLE_ROUTE["query"])
        explicit_variables = cls._extract_variables(normalized)
        implicit_variables = cls._infer_implicit_variables(
            question=normalized,
            task_type=task_type,
            explicit_variables=explicit_variables,
        )
        resolved_variables = list(dict.fromkeys(explicit_variables + implicit_variables))
        time_windows = cls._extract_time_windows(normalized)
        metrics = cls._extract_metrics(normalized)
        conditions = cls._extract_conditions(normalized)
        business_intent = [token for token in cls.BUSINESS_RULES if token.lower() in normalized.lower()]
        planning = cls._build_planning(
            task_type=task_type,
            answer_mode=answer_mode,
            preferred_table_family=preferred_table_family,
            preferred_endpoints=preferred_endpoints,
            explicit_variables=explicit_variables,
            implicit_variables=implicit_variables,
            resolved_variables=resolved_variables,
            time_windows=time_windows,
            metrics=metrics,
            conditions=conditions,
        )
        execution_blueprint = cls._build_execution_blueprint(
            task_type=task_type,
            answer_mode=answer_mode,
            preferred_table_family=preferred_table_family,
            preferred_endpoints=preferred_endpoints,
            resolved_variables=resolved_variables,
            time_windows=time_windows,
            metrics=metrics,
            conditions=conditions,
            question=normalized,
        )
        return QuestionAnalysis(
            question=normalized,
            task_type=task_type,
            answer_mode=answer_mode,
            preferred_table_family=preferred_table_family,
            preferred_endpoints=preferred_endpoints,
            explicit_variables=explicit_variables,
            implicit_variables=implicit_variables,
            resolved_variables=resolved_variables,
            time_windows=time_windows,
            metrics=metrics,
            conditions=conditions,
            business_intent=business_intent,
            planning=planning,
            execution_blueprint=execution_blueprint,
        )

    @classmethod
    def build_execution_context(cls, request_context: Dict[str, Any], question: str) -> Dict[str, Any]:
        context = dict(request_context or {})
        analysis = cls.analyze(question)
        context["__task3_analysis__"] = analysis.to_context_dict()
        context.setdefault("task3_question_type", analysis.task_type)
        context.setdefault("task3_answer_mode", analysis.answer_mode)
        context.setdefault("task3_preferred_table_family", analysis.preferred_table_family)
        context.setdefault("task3_preferred_endpoints", analysis.preferred_endpoints)
        context.setdefault("task3_explicit_variables", analysis.explicit_variables)
        context.setdefault("task3_implicit_variables", analysis.implicit_variables)
        context.setdefault("task3_resolved_variables", analysis.resolved_variables)
        context.setdefault("task3_time_windows", analysis.time_windows)
        context.setdefault("task3_execution_blueprint", analysis.execution_blueprint)
        return context

    @classmethod
    def build_structured_result(
        cls,
        question: str,
        final_answer: Any,
        analysis: Dict[str, Any] | None,
        tool_calls: List[Any],
        memory_messages: List[Any],
    ) -> Dict[str, Any]:
        analysis = dict(analysis or {})
        supporting_variables = list(dict.fromkeys(analysis.get("resolved_variables") or analysis.get("explicit_variables") or []))
        supporting_time_windows = cls._normalize_supporting_time_windows(analysis.get("time_windows") or [])
        planning = analysis.get("planning") or []
        execution_blueprint = analysis.get("execution_blueprint") or []
        intermediate_results = cls._collect_intermediate_results(tool_calls, memory_messages)
        used_tools = cls._collect_used_tools(tool_calls)
        used_endpoints = cls._collect_used_endpoints(tool_calls)
        evidence_summary = cls._build_evidence_summary(intermediate_results, supporting_variables, supporting_time_windows)
        final_answer_value = cls._normalize_final_answer(final_answer)
        return {
            "question": question,
            "task_type": analysis.get("task_type", ""),
            "answer_mode": analysis.get("answer_mode", ""),
            "preferred_table_family": analysis.get("preferred_table_family", ""),
            "preferred_endpoints": analysis.get("preferred_endpoints", []),
            "planning": planning,
            "execution_blueprint": execution_blueprint,
            "intermediate_results": intermediate_results,
            "used_tools": used_tools,
            "used_endpoints": used_endpoints,
            "evidence_summary": evidence_summary,
            "supporting_variables": supporting_variables,
            "supporting_time_windows": supporting_time_windows,
            "final_answer": final_answer_value,
            "human_readable_answer": cls.to_human_readable_answer(final_answer_value),
        }

    @classmethod
    def render_structured_result(cls, payload: Dict[str, Any]) -> str:
        lines = [
            "Structured result:",
            json.dumps(payload, ensure_ascii=False, indent=2),
        ]
        final_text = payload.get("human_readable_answer") or cls.to_human_readable_answer(payload.get("final_answer"))
        lines.append("")
        lines.append(f"Final answer: {final_text}")
        return "\n".join(lines)

    @classmethod
    def to_human_readable_answer(cls, final_answer: Any) -> str:
        value = cls._normalize_final_answer(final_answer)
        if value is None or value == "":
            return "--"
        if isinstance(value, str):
            return value
        if not isinstance(value, dict):
            return str(value)

        def window_text(window: Dict[str, Any] | None) -> str:
            if not isinstance(window, dict):
                return "--"
            return f"{window.get('start', '--')} 至 {window.get('end', '--')}"

        def metric_text(metric: Any) -> str:
            return {
                "max": "最大值",
                "min": "最小值",
                "mean": "平均值",
                "avg": "平均值",
                "range": "波动范围",
                "std": "标准差",
                "exists": "是否存在",
                "count": "数量",
                "ratio": "占比",
            }.get(metric, str(metric))

        if value.get("target_state_variable") and isinstance(value.get("paths"), dict):
            lines = [
                f"围绕 {value['target_state_variable']} 在 {value.get('event_time') or '--'} 的事件进行响应分析，结论为"
                f"{'已形成有效响应' if value.get('consistent_response') else '未形成有效响应'}。"
            ]
            if value.get("rule"):
                lines.append(f"判定依据：{value['rule']}")
            for path_name, payload in value["paths"].items():
                result = payload.get("result") if isinstance(payload, dict) else {}
                variable = payload.get("variable", path_name) if isinstance(payload, dict) else path_name
                parts = [f"{variable}：{'已观察到响应' if result.get('found') else '未观察到响应'}"]
                if "baseline" in result:
                    parts.append(f"基线 {result['baseline']}")
                if "threshold_delta" in result:
                    parts.append(f"阈值变化 {result['threshold_delta']}")
                if result.get("direction"):
                    direction_text = {"up": "上升", "down": "下降"}.get(result["direction"], result["direction"])
                    parts.append(f"方向 {direction_text}")
                lines.append(" - " + "，".join(parts))
            return "\n".join(lines)

        if {"aggregation_rule", "paths", "conclusion"} <= set(value.keys()):
            lines = [f"结论：{value.get('conclusion', '--')}。"]
            lines.append(f"聚合规则：{value.get('aggregation_rule', '--')}")
            if value.get("support_count") is not None:
                lines.append(f"支撑路径数：{value.get('support_count')}")
            for name, detail in (value.get("paths") or {}).items():
                lines.append(f" - {name}：{json.dumps(detail, ensure_ascii=False)}")
            return "\n".join(lines)

        if value.get("state_variable") and value.get("target_variable") and isinstance(value.get("target_value_at_event"), dict):
            return (
                f"{value['state_variable']} 在 {value.get('event_time') or value.get('time') or '--'} "
                f"发生 {value.get('transition') or '状态切换'}，当时 {value['target_variable']} 的值为 "
                f"{value['target_value_at_event'].get('value')}。"
            )

        if value.get("state_variable") and "time" in value and "transition" in value and "target_variable" not in value:
            return (
                f"{value['state_variable']} 首次发生 {value.get('transition', '状态切换')} 的时间点为 "
                f"{value.get('time', '--')}。"
            )

        if value.get("variable") and value.get("metric") and "value" in value:
            return (
                f"{value['variable']} 在 {window_text(value.get('time_window'))} 的{metric_text(value.get('metric'))}"
                f"是 {value.get('value')}，共 {value.get('record_count', 0)} 条记录。"
            )

        if value.get("variable") and value.get("metric") == "exists" and "answer" in value:
            return (
                f"{value['variable']} 在 {window_text(value.get('time_window'))} 内"
                f"{'存在' if value.get('answer') else '不存在'}满足“{value.get('condition', '--')}”的记录。"
                f"命中 {value.get('matched_count', 0)} 条，总记录 {value.get('total_count', 0)} 条。"
            )

        if value.get("state_variable") and isinstance(value.get("nearest_record"), dict):
            return (
                f"在 {value.get('query_time', '--')} 附近，{value['state_variable']} 最近一条状态记录时间为 "
                f"{value['nearest_record'].get('time', '--')}，取值为 {value['nearest_record'].get('value', '--')}。"
                f"{'因此目标状态判断为“是”。' if value.get('answer') is True else ('因此目标状态判断为“否”。' if value.get('answer') is False else '')}"
            )

        if value.get("state_variable") and value.get("target_variable") and isinstance(value.get("target_value_at_event"), dict):
            return (
                f"{value['state_variable']} 在 {value.get('event_time') or value.get('time') or '--'} "
                f"发生 {value.get('transition') or '状态切换'}，当时 {value['target_variable']} 的值为 "
                f"{value['target_value_at_event'].get('value')}。"
            )

        if "state_1_range" in value and "state_0_range" in value:
            larger_range = value.get("larger_range", "--")
            obvious = value.get("obvious_difference")
            summary = "明显不同" if obvious else "没有明显不同"
            return (
                f"比较 Op_Burner_2=1 和 Op_Burner_2=0 两种状态下，Boiler_S_Temp_1 的波动范围{summary}。"
                f"其中，Op_Burner_2=1 时波动范围为 {value.get('state_1_range')}，"
                f"Op_Burner_2=0 时波动范围为 {value.get('state_0_range')}，"
                f"相对差异为 {value.get('relative_range_difference')}。"
                f"{larger_range} 状态下的波动更大。"
                f"{'判定依据：' + value.get('criterion') if value.get('criterion') else ''}"
            )

        if value.get("state_variable") and isinstance(value.get("mean_result"), dict):
            result = value["mean_result"]
            return (
                f"{value['state_variable']} 在 {value.get('event_time') or '--'} 发生事件后，"
                f"{result.get('variable')} 在 {window_text(result.get('time_window'))} 内的{metric_text(result.get('metric'))}为 {result.get('value')}，"
                f"共 {result.get('record_count', 0)} 条记录。"
            )

        if value.get("event_time") and "range" in value:
            return (
                f"以 {value['event_time']} 为起点的窗口 {window_text(value.get('window'))} 内，共 {value.get('record_count', 0)} 条记录，"
                f"波动范围为 {value.get('range')}，最大值 {value.get('max')}，最小值 {value.get('min')}。"
            )

        if value.get("event_time") and value.get("condition") and "exists" in value:
            if value.get("exists"):
                return (
                    f"从 {value['event_time']} 开始的窗口 {window_text(value.get('window'))} 内，存在满足“{value['condition']}”的记录；"
                    f"首次出现时间为 {value.get('first_time', '--')}。"
                )
            return (
                f"从 {value['event_time']} 开始的窗口 {window_text(value.get('window'))} 内，没有出现满足“{value['condition']}”的记录。"
            )

        if {"segment_count_total", "segments"} <= set(value.keys()):
            return f"共识别出 {value.get('segment_count_total', 0)} 段满足“{value.get('condition', '目标条件')}”的时间段。"

        if {"segment_count_total", "segments_preview"} <= set(value.keys()):
            return f"共识别出 {value.get('segment_count_total', 0)} 段满足目标条件的时间段，当前展示前 {len(value.get('segments_preview') or [])} 段作为证据。"

        if {"condition", "first_5_windows", "window_count_returned"} <= set(value.keys()):
            return f"共找到 {value.get('window_count_returned', 0)} 个满足“{value.get('condition', '--')}”的窗口，当前展示前 {len(value.get('first_5_windows') or [])} 个。"

        if {"source_variable", "target_variable", "sync_same_direction"} <= set(value.keys()):
            return (
                f"{value.get('source_variable')} 对应窗口 {window_text(value.get('source_window'))} 内，与 "
                f"{value.get('target_variable')} 在同窗口内的变化方向"
                f"{'一致' if value.get('sync_same_direction') else '不一致'}。"
            )

        if {"count", "duration_minutes", "start", "end", "found"} <= set(value.keys()):
            if value.get("found"):
                return (
                    f"找到满足条件的状态持续区间，共 {value.get('count', 0)} 条记录，"
                    f"从 {value.get('start', '--')} 到 {value.get('end', '--')}，持续 {value.get('duration_minutes', 0)} 分钟。"
                )
            return "未找到满足条件的状态持续区间。"

        if {"events", "faster_stabilization", "stable_time"} <= set(value.keys()):
            return (
                f"比较启动/停机相关事件后，"
                f"{'启动后的稳定速度更快' if value.get('faster_stabilization') else '停机后的稳定速度更快或无明显优势'}。"
                f"关键稳定时间为 {value.get('stable_time', '--')}。"
            )

        if {"after_start", "after_stop", "same_direction", "start_event", "stop_event"} <= set(value.keys()):
            return (
                f"比较启动事件 {value.get('start_event', '--')} 与停机事件 {value.get('stop_event', '--')} 后的变化，"
                f"{'两者方向一致' if value.get('same_direction') else '两者方向不一致'}。"
            )

        if {"difference_type", "segment_count_total", "state_variable", "threshold", "variables"} <= set(value.keys()):
            return (
                f"围绕 {value.get('state_variable', '--')} 进行多条件异常分析，识别到 {value.get('segment_count_total', 0)} 段"
                f"{value.get('difference_type', '异常差异')}，判定阈值为 {value.get('threshold', '--')}。"
            )

        if {"event_time", "paths", "reasonable_response"} <= set(value.keys()):
            lines = [
                f"在 {value.get('event_time', '--')} 的事件后，"
                f"{'形成了合理响应' if value.get('reasonable_response') else '未形成合理响应'}。"
            ]
            if value.get("response_order"):
                lines.append(f"响应顺序：{value.get('response_order')}")
            for name, detail in (value.get("paths") or {}).items():
                lines.append(f" - {name}：{json.dumps(detail, ensure_ascii=False)}")
            return "\n".join(lines)

        if value.get("transformation") and isinstance(value.get("variables"), dict):
            lines = [
                f"{value.get('state_variable') or '目标状态变量'} "
                f"{'在 ' + value['event_time'] if value.get('event_time') else ''} 对应的 {value['transformation']} 分析结果如下："
            ]
            for variable_name, detail in value["variables"].items():
                if not isinstance(detail, dict):
                    lines.append(f" - {variable_name}：{detail}")
                    continue
                if {"running", "stopped", "mean_difference", "obvious_difference"} <= set(detail.keys()):
                    lines.append(
                        f" - {variable_name}：运行状态均值 {detail.get('running', {}).get('mean', '--')}，"
                        f"停机状态均值 {detail.get('stopped', {}).get('mean', '--')}，"
                        f"{'差异明显' if detail.get('obvious_difference') else '差异不明显'}。"
                    )
                    continue
                if {"running_anomaly_count", "stopped_anomaly_count", "running_ratio", "mainly_running"} <= set(detail.keys()):
                    lines.append(
                        f" - {variable_name}：运行期异常 {detail.get('running_anomaly_count', 0)} 次，"
                        f"停机期异常 {detail.get('stopped_anomaly_count', 0)} 次，"
                        f"{'异常主要集中在运行期间' if detail.get('mainly_running') else '异常不主要集中在运行期间'}。"
                    )
                    continue
                if "stable" in detail:
                    lines.append(
                        f" - {variable_name}：{'较稳定' if detail['stable'] else '不稳定'}，"
                        f"波动范围 {detail.get('resampled_stats', {}).get('range', '--')}，"
                        f"标准差 {detail.get('resampled_stats', {}).get('std', '--')}"
                    )
                    continue
                if "rate_intensified" in detail:
                    lines.append(
                        f" - {variable_name}：变化速率{'加剧' if detail['rate_intensified'] else '未加剧'}，"
                        f"前段平均绝对变化率 {detail.get('early_abs_rate_mean', '--')}，"
                        f"后段为 {detail.get('late_abs_rate_mean', '--')}"
                    )
                    continue
                if "segment_count_total" in detail:
                    lines.append(
                        f" - {variable_name}：阈值 {detail.get('threshold', '--')}，"
                        f"命中时间段 {detail.get('segment_count_total', 0)} 段"
                    )
                    continue
                if {"removed_count", "threshold_after_removal", "before_abnormal_count", "after_segment_count_total"} <= set(detail.keys()):
                    lines.append(
                        f" - {variable_name}：剔除异常点 {detail.get('removed_count', 0)} 个后，"
                        f"阈值按 {detail.get('threshold_after_removal', '--')} 判断，"
                        f"异常段数仍为 {detail.get('after_segment_count_total', 0)} 段。"
                    )
                    continue
                lines.append(f" - {variable_name}：{json.dumps(detail, ensure_ascii=False)}")
            if "obvious_difference" in value:
                lines.append(f"总体判断：{'存在明显差异' if value['obvious_difference'] else '不存在明显差异'}。")
            if "mainly_concentrated_in_running" in value:
                lines.append(
                    f"总体判断：{'异常主要集中在运行期间' if value['mainly_concentrated_in_running'] else '异常不主要集中在运行期间'}。"
                )
            if "conclusion_changed" in value:
                lines.append(f"总体判断：{'结论发生变化' if value['conclusion_changed'] else '结论未发生变化'}。")
            if "stable" in value:
                lines.append(f"总体判断：{'整体较稳定' if value['stable'] else '整体不稳定'}。")
            if "exists" in value:
                lines.append(f"总体判断：{'存在目标现象' if value['exists'] else '不存在目标现象'}。")
            return "\n".join(lines)

        if value.get("condition") and "exists" in value:
            if value.get("exists"):
                return f"{window_text(value.get('window'))} 内存在满足“{value['condition']}”的记录。"
            return f"{window_text(value.get('window'))} 内没有满足“{value['condition']}”的记录。"

        if "answer" in value and not isinstance(value["answer"], (dict, list)):
            return f"答案是 {value['answer']}。"

        return json.dumps(value, ensure_ascii=False)

    @classmethod
    def _infer_task_type(cls, question: str) -> str:
        lowered = question.lower()
        business_hits = any(token.lower() in lowered for token in cls.BUSINESS_RULES)
        has_binary_state_comparison = ("=1" in question and "=0" in question)
        if cls._is_startup_response_question(question):
            return "comparison"
        has_state_terms = any(token in question for token in ["启动", "停机", "状态", "运行"]) or any(
            token in lowered for token in ["state", "running", "stopped"]
        )
        has_relative_window = any(token in question for token in ["前后", "之前", "之后", "分钟内", "小时内"])
        has_change_metric = any(token in question for token in ["变化", "差值", "均值变化", "比较", "更高", "更低", "不同", "明显不同", "波动范围"])

        if business_hits and not has_state_terms:
            return "business_explanation"

        if has_binary_state_comparison and ("?" in question or "是否" in question or has_change_metric):
            return "comparison"

        if has_state_terms and (has_relative_window or has_change_metric):
            return "comparison"

        if has_state_terms and any(token in question for token in ["不同", "明显不同", "波动范围"]):
            return "comparison"

        if any(
            token in lowered
            for token in ["前后", "首次启动", "首次停机", "均值变化", "变化", "bridge", "chain", "intersection", "比较"]
        ):
            return "comparison"
        for task_type, keywords in cls.TASK_TYPE_RULES:
            if any(keyword.lower() in lowered for keyword in keywords):
                return task_type
        return "query"

    @staticmethod
    def _infer_answer_mode(task_type: str) -> str:
        if task_type in {"comparison", "trend", "anomaly"}:
            return "python"
        if task_type == "business_explanation":
            return "hybrid"
        if task_type in {"state_query", "stat_query"}:
            return "query"
        return "hybrid"

    @staticmethod
    def _extract_variables(question: str) -> List[str]:
        candidates = re.findall(r"\b[A-Za-z0-9_]+\b", question)
        variables: List[str] = []
        for token in candidates:
            if len(token) < 3:
                continue
            if "_" not in token and not (re.search(r"[A-Za-z]", token) and re.search(r"\d", token)):
                continue
            variables.append(token)
        return list(dict.fromkeys(variables))

    @classmethod
    def _infer_implicit_variables(
        cls,
        question: str,
        task_type: str,
        explicit_variables: List[str],
    ) -> List[str]:
        lowered = question.lower()
        implicit: List[str] = []
        explicit_text = " ".join(explicit_variables).lower()
        burner_index = cls._extract_burner_index(question)
        if cls._is_startup_response_question(question) and burner_index is not None:
            for variable in (f"Op_Burner_{burner_index}", f"Burner_Load_{burner_index}"):
                if variable.lower() not in explicit_text:
                    implicit.append(variable)

        if "启动" in question or "停机" in question or "状态" in question:
            if "jz_run" not in explicit_text:
                implicit.append("*JZ_Run")

        if any(token in question for token in ["温度", "均值变化", "趋势", "异常"]):
            if not any(item.endswith("_T") for item in explicit_variables):
                implicit.append("*_T")

        for hint_task_type, hint in cls.IMPLICIT_VARIABLE_HINTS:
            if task_type == hint_task_type and hint.lower() not in explicit_text and hint not in implicit:
                if hint == "JZ_Run":
                    implicit.append("*JZ_Run")
                elif hint == "LDSCS_T":
                    implicit.append("*LDSCS_T")

        if task_type == "business_explanation" and "价格" in question and "SLG_JZ4_P_WG_TOTAL" not in explicit_variables:
            implicit.append("*_TOTAL")

        return list(dict.fromkeys(implicit))

    @classmethod
    def _extract_metrics(cls, question: str) -> List[str]:
        lowered = question.lower()
        metrics = []
        for metric, keywords in cls.METRIC_RULES:
            if any(keyword.lower() in lowered for keyword in keywords):
                metrics.append(metric)
        return metrics

    @staticmethod
    def _extract_conditions(question: str) -> List[str]:
        separators = ["且", "并且", "同时", "and", "when", "如果", "其中", "条件"]
        conditions = []
        for sep in separators:
            if sep in question:
                parts = [item.strip(" ，,。；;") for item in question.split(sep) if item.strip()]
                for part in parts[1:]:
                    if part and part not in conditions:
                        conditions.append(part)
        threshold_patterns = re.findall(r"[<>]=?\s*\d+(?:\.\d+)?", question)
        for item in threshold_patterns:
            if item not in conditions:
                conditions.append(item)
        return conditions

    @staticmethod
    def _extract_time_windows(question: str) -> List[Dict[str, str]]:
        windows: List[Dict[str, str]] = []
        range_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\s*(?:至|到|-|~)\s*(\d{2}:\d{2}|\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)"
        )
        for match in range_pattern.finditer(question):
            start = match.group(1)
            end = match.group(2)
            if len(end) == 5 and len(start) >= 10:
                end = f"{start[:10]} {end}"
            windows.append({"name": "query_window", "start": start, "end": end})

        point_pattern = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})")
        for match in point_pattern.finditer(question):
            point = match.group(1)
            candidate = {"name": "query_time", "start": point, "end": point}
            if not windows and candidate not in windows:
                windows.append(candidate)

        relative_window_pattern = re.compile(r"前后\s*(\d+)\s*分钟")
        for match in relative_window_pattern.finditer(question):
            windows.append({"name": "relative_window_minutes", "start": f"-{match.group(1)}m", "end": f"+{match.group(1)}m"})

        after_window_pattern = re.compile(r"后\s*(\d+)\s*分钟(?:内)?")
        for match in after_window_pattern.finditer(question):
            candidate = {"name": "relative_window_after_minutes", "start": "anchor", "end": f"+{match.group(1)}m"}
            if candidate not in windows:
                windows.append(candidate)

        before_window_pattern = re.compile(r"前\s*(\d+)\s*分钟(?:内)?")
        for match in before_window_pattern.finditer(question):
            candidate = {"name": "relative_window_before_minutes", "start": f"-{match.group(1)}m", "end": "anchor"}
            if candidate not in windows:
                windows.append(candidate)

        burner_index = Task3Analyzer._extract_burner_index(question)
        if Task3Analyzer._is_startup_response_question(question) and burner_index is not None:
            for candidate in (
                {"name": "startup_event_anchor", "start": f"Op_Burner_{burner_index}:0->1", "end": f"Op_Burner_{burner_index}:0->1"},
                {"name": "startup_window_before_minutes", "start": f"-{Task3Analyzer.STARTUP_WINDOW_MINUTES}m", "end": "anchor"},
                {"name": "startup_window_after_minutes", "start": "anchor", "end": f"+{Task3Analyzer.STARTUP_WINDOW_MINUTES}m"},
            ):
                if candidate not in windows:
                    windows.append(candidate)

        return windows

    @classmethod
    def _normalize_supporting_time_windows(cls, windows: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if not windows:
            return []

        normalized: List[Dict[str, str]] = []
        for item in windows:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or "query_window"
            start = cls._to_iso_z(item.get("start"))
            end = cls._to_iso_z(item.get("end"))
            if not start or not end:
                continue
            normalized.append({"name": name, "start": start, "end": end})

        query_windows = [item for item in normalized if item.get("name") == "query_window"]
        if query_windows:
            return query_windows[:1]
        query_times = [item for item in normalized if item.get("name") == "query_time"]
        if query_times:
            return query_times[:1]
        return normalized

    @staticmethod
    def _to_iso_z(value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if not text or "anchor" in text or "->" in text or text.startswith(("+", "-")):
            return text
        if text.endswith("Z") and "T" in text:
            return text
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}", text):
            return text.replace(" ", "T") + ":00Z"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text):
            return text + ":00Z"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return text + "T00:00:00Z"
        return text

    @staticmethod
    def _build_planning(
        task_type: str,
        answer_mode: str,
        preferred_table_family: str,
        preferred_endpoints: List[str],
        explicit_variables: List[str],
        implicit_variables: List[str],
        resolved_variables: List[str],
        time_windows: List[Dict[str, str]],
        metrics: List[str],
        conditions: List[str],
    ) -> List[str]:
        planning = [
            f"Classify the question as {task_type}.",
            f"Use answer mode {answer_mode}.",
            f"Prefer table family {preferred_table_family}.",
            f"Prefer endpoints: {', '.join(preferred_endpoints)}.",
        ]
        if explicit_variables:
            planning.append(f"Extract explicit variables: {', '.join(explicit_variables)}.")
        if implicit_variables:
            planning.append(f"Complete implicit variables from metadata hints: {', '.join(implicit_variables)}.")
        if resolved_variables:
            planning.append(f"Resolve final variable set: {', '.join(resolved_variables)}.")
        if time_windows:
            planning.append("Resolve exact or relative time windows before query execution.")
        if any(item.get("name") == "startup_event_anchor" for item in time_windows):
            planning.append("Find the burner startup anchor from the target 0->1 transition before judging response.")
            planning.append("Compare Burner_Load and related response signals in the before/after windows around startup.")
        if conditions:
            planning.append(f"Apply explicit conditions: {'; '.join(conditions)}.")
        if metrics:
            planning.append(f"Compute required metrics: {', '.join(metrics)}.")
        if answer_mode == "python":
            planning.append("Break the task into stable intermediate computation steps instead of free-form answer generation.")
        if answer_mode == "query":
            planning.append("Prefer direct endpoint-backed retrieval and keep the answer tied to queried records.")
        if answer_mode == "hybrid":
            planning.append("Combine retrieved facts with constrained business explanation.")
        planning.append("Return a structured answer with evidence, variables, time windows, and final answer.")
        return planning

    @classmethod
    def _build_execution_blueprint(
        cls,
        task_type: str,
        answer_mode: str,
        preferred_table_family: str,
        preferred_endpoints: List[str],
        resolved_variables: List[str],
        time_windows: List[Dict[str, str]],
        metrics: List[str],
        conditions: List[str],
        question: str,
    ) -> List[Dict[str, Any]]:
        endpoints = preferred_endpoints or ["point_hourly"]
        primary_endpoint = endpoints[0]
        primary_tool = "query_homework2_platform_api" if answer_mode in {"query", "hybrid"} else "query_local_position_timeseries"
        variable_list = resolved_variables or ["resolve_from_metadata"]
        metric_list = metrics or ["derive_from_question"]
        window_names = [item.get("name", "query_window") for item in time_windows] or ["implicit_or_full_range"]

        blueprint: List[Dict[str, Any]] = [
            {
                "step": 1,
                "stage": "parse",
                "action": "extract_entities_and_constraints",
                "tool_name": "Task3Analyzer",
                "endpoint": None,
                "inputs": {
                    "variables": variable_list,
                    "time_windows": window_names,
                    "conditions": conditions,
                    "metrics": metric_list,
                },
                "output": "normalized_query_spec",
            },
            {
                "step": 2,
                "stage": "route",
                "action": "select_table_family_and_endpoint",
                "tool_name": "routing_rules",
                "endpoint": primary_endpoint,
                "inputs": {
                    "task_type": task_type,
                    "answer_mode": answer_mode,
                    "preferred_table_family": preferred_table_family,
                    "candidate_endpoints": endpoints,
                },
                "output": "query_plan",
            },
        ]

        if any(item.get("name") == "startup_event_anchor" for item in time_windows):
            blueprint.append(
                {
                    "step": len(blueprint) + 1,
                    "stage": "anchor",
                    "action": "find_state_transition_anchor",
                    "tool_name": primary_tool,
                    "endpoint": primary_endpoint,
                    "inputs": {
                        "transition": "0->1",
                        "variables": [item for item in variable_list if "Run" in item or "Burner" in item] or variable_list,
                    },
                    "output": "event_anchor_time",
                }
            )

        blueprint.append(
            {
                "step": len(blueprint) + 1,
                "stage": "query",
                "action": "retrieve_records_or_series",
                "tool_name": primary_tool,
                "endpoint": primary_endpoint,
                "inputs": {
                    "variables": variable_list,
                    "time_windows": window_names,
                    "conditions": conditions or ["none"],
                },
                "output": "raw_records_or_aligned_series",
            }
        )

        analysis_action = {
            "stat_query": "aggregate_metric",
            "state_query": "state_lookup",
            "comparison": "window_alignment_and_comparison",
            "trend": "trend_segmentation_or_slope_analysis",
            "anomaly": "threshold_or_segment_detection",
            "business_explanation": "fact_retrieval_then_business_interpretation",
            "query": "direct_record_selection",
        }.get(task_type, "deterministic_post_processing")

        blueprint.append(
            {
                "step": len(blueprint) + 1,
                "stage": "analysis",
                "action": analysis_action,
                "tool_name": "python_analysis_operator" if answer_mode == "python" else primary_tool,
                "endpoint": "local_positions" if answer_mode == "python" else primary_endpoint,
                "inputs": {
                    "variables": variable_list,
                    "metrics": metric_list,
                    "task_type": task_type,
                },
                "output": "intermediate_evidence",
            }
        )

        blueprint.append(
            {
                "step": len(blueprint) + 1,
                "stage": "answer",
                "action": "package_answer_with_evidence",
                "tool_name": "Task3Analyzer",
                "endpoint": None,
                "inputs": {
                    "question": question,
                    "supporting_variables": variable_list,
                    "supporting_time_windows": window_names,
                },
                "output": "structured_answer",
            }
        )
        return blueprint

    @staticmethod
    def _collect_intermediate_results(tool_calls: List[Any], memory_messages: List[Any]) -> List[str]:
        results: List[str] = []
        for call in tool_calls[-6:]:
            name = getattr(call, "function_name", None) or getattr(call, "tool_name", "") or "tool"
            status = getattr(call, "status", "unknown")
            result = getattr(call, "result", None)
            snippet = str(result)
            if len(snippet) > 300:
                snippet = snippet[:300].rstrip() + "..."
            results.append(f"{name} [{status}]: {snippet}")
        for msg in memory_messages[-6:]:
            if getattr(msg, "role", None) != "tool":
                continue
            content = str(getattr(msg, "content", "") or "")
            content = " ".join(content.split())
            if not content:
                continue
            if len(content) > 240:
                content = content[:240].rstrip() + "..."
            line = f"{getattr(msg, 'name', None) or 'tool'}: {content}"
            if line not in results:
                results.append(line)
        return results[:8]

    @staticmethod
    def _collect_used_tools(tool_calls: List[Any]) -> List[str]:
        names: List[str] = []
        for call in tool_calls:
            name = getattr(call, "function_name", None) or getattr(call, "tool_name", "") or ""
            if name and name not in names:
                names.append(name)
        return names

    @staticmethod
    def _collect_used_endpoints(tool_calls: List[Any]) -> List[str]:
        endpoints: List[str] = []
        for call in tool_calls:
            parameters = getattr(call, "parameters", {}) or {}
            endpoint = parameters.get("endpoint")
            if endpoint and endpoint not in endpoints:
                endpoints.append(str(endpoint))
        return endpoints

    @staticmethod
    def _build_evidence_summary(
        intermediate_results: List[str],
        supporting_variables: List[str],
        supporting_time_windows: List[Dict[str, str]],
    ) -> str:
        parts: List[str] = []
        if supporting_variables:
            parts.append(f"variables={', '.join(supporting_variables)}")
        if supporting_time_windows:
            rendered_windows = [
                f"{item.get('name', 'window')}:{item.get('start', '')}->{item.get('end', '')}"
                for item in supporting_time_windows
            ]
            parts.append(f"time_windows={'; '.join(rendered_windows)}")
        if intermediate_results:
            parts.append(f"observations={len(intermediate_results)}")
        return " | ".join(parts)

    @staticmethod
    def _normalize_final_answer(final_answer: Any) -> Any:
        if isinstance(final_answer, str):
            stripped = final_answer.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    return json.loads(stripped)
                except Exception:
                    return stripped
            fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
            if fenced_match:
                try:
                    return json.loads(fenced_match.group(1))
                except Exception:
                    pass
            return stripped
        return final_answer

    @classmethod
    def _is_startup_response_question(cls, question: str) -> bool:
        lowered = str(question or "").lower()
        return (
            any(token in str(question or "") for token in cls.STARTUP_RESPONSE_KEYWORDS)
            and ("燃烧器" in str(question or "") or "burner" in lowered)
        )

    @staticmethod
    def _extract_burner_index(question: str):
        text = str(question or "")
        for pattern in (r"(\d+)\s*号燃烧器", r"burner[_\s-]?(\d+)"):
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    return None
        return None
