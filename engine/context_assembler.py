"""
Context assembler for config agents.

Centralizes prompt assembly so system prompt, tools, runtime state, external
skills, workspace knowledge and memory share one budget instead of being
appended independently.
"""
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.memory.utils import estimate_tokens


class ContextAssembler:
    """Build OpenAI-compatible messages with a large-context-first policy."""

    DEFAULT_PROMPT_BUDGET = int(os.getenv("AGENT_PROMPT_BUDGET_TOKENS", "900000"))
    TOOL_BUDGET = int(os.getenv("AGENT_TOOL_CONTEXT_BUDGET_TOKENS", "260000"))
    FEW_SHOT_BUDGET = int(os.getenv("AGENT_FEW_SHOT_CONTEXT_BUDGET_TOKENS", "120000"))
    RUNTIME_STATE_BUDGET = int(os.getenv("AGENT_RUNTIME_CONTEXT_BUDGET_TOKENS", "180000"))
    EXTERNAL_SKILL_BUDGET = int(os.getenv("AGENT_SKILL_CONTEXT_BUDGET_TOKENS", "180000"))
    MAX_SINGLE_MESSAGE_TOKENS = int(os.getenv("AGENT_MAX_SINGLE_MESSAGE_TOKENS", "260000"))
    WORKSPACE_FILE_INDEX_LIMIT = int(os.getenv("AGENT_WORKSPACE_FILE_INDEX_LIMIT", "2000"))

    def __init__(self, agent: Any, memory_manager: Any, execution_context: Optional[Any] = None):
        self.agent = agent
        self.memory_manager = memory_manager
        self.execution_context = execution_context

    def build_messages(self, context_vars: Dict[str, Any] = None, tools: List[Dict] = None) -> List[Dict]:
        context_vars = context_vars or {}
        system_prompt = self._build_system_prompt(context_vars, tools or [])
        messages = [{"role": "system", "content": system_prompt}]

        budget = self._prompt_budget()
        used = self._messages_tokens(messages)
        remaining = max(0, budget - used)

        memory_messages = self._build_memory_messages()
        messages.extend(self._fit_messages(memory_messages, remaining))
        return messages

    def _build_system_prompt(self, context_vars: Dict[str, Any], tools: List[Dict]) -> str:
        system_prompt = self.agent.prompt_config.system_prompt or "You are a helpful data agent."
        for key, value in context_vars.items():
            system_prompt = system_prompt.replace(f"{{{{{key}}}}}", str(value))

        sections = [system_prompt]
        for section in (
            self._build_multi_layer_context_section(),
            self._build_homework2_platform_section(),
            self._build_homework3_output_section(),
            self._build_task3_analysis_section(context_vars),
            self._build_operating_contract(),
            self._build_workspace_files_section(context_vars),
            self._build_runtime_state_section(),
            self._build_external_skills_section(context_vars),
            self._build_tools_section(tools) if tools else self._build_no_tools_section(),
            self._build_few_shot_section(),
        ):
            if section:
                sections.append(section)

        return "\n\n".join(section for section in sections if section)

    def _build_multi_layer_context_section(self) -> str:
        cfg = getattr(self.agent, "memory_config", None)
        if not cfg or getattr(cfg, "strategy", None) != "hierarchical_file":
            return ""
        return (
            "---\n"
            "Multi-layer context mechanism:\n"
            "- Layer 1: current-session short-term dialogue and the latest user goal.\n"
            "- Layer 2: long-term memory accumulated across sessions, including durable preferences and reusable procedures.\n"
            "- Layer 3: recalled similar historical cases, including prior query paths and conclusions.\n"
            "- Layer 4: metadata, annotations, schema notes, skills, and other knowledge-layer files discovered in the workspace.\n"
            "- Layer 5: runtime evidence from the current round, especially tool observations and intermediate results.\n"
            "- Use recalled context to choose tables, fields, filters, time windows, and analysis steps more accurately.\n"
            "- When conflict exists, prefer the current user request, current-round tool evidence, and actual data-lake results.\n"
            "---"
        )

    def _build_homework2_platform_section(self) -> str:
        try:
            from config import settings
        except Exception:
            return ""

        return (
            "---\n"
            "Homework 2 platform context:\n"
            f"- platform_base_url: {settings.homework2_platform_base_url}\n"
            f"- project_dir: {settings.homework2_project_dir}\n"
            f"- data_dir: {settings.homework2_data_dir}\n"
            f"- dataset_summary: {settings.homework2_dataset_summary}\n"
            "- When the question asks about real statistics, predictions, anomalies, prices, or system status, prefer querying the real platform or data-lake tools.\n"
            "---"
        )

    def _build_homework3_output_section(self) -> str:
        return (
            "---\n"
            "Homework 3 output requirements:\n"
            "- Prefer an explicit reasoning trace: variable selection -> time window selection -> query/computation -> final answer.\n"
            "- If structured output is suitable, prefer fields like planning, intermediate_results, supporting_variables, supporting_time_windows, and final_answer.\n"
            "- Keep intermediate_results grounded in evidence such as variable names, time windows, metrics, values, recent records, and judgement outcomes.\n"
            "- Make the final answer machine-readable whenever possible: return a compact JSON object with keys such as variable, state_variable, time_window, metric, value, record_count, answer, exists, event_time, count, segment_count_total, paths, conclusion, and supporting numeric fields.\n"
            "- Avoid returning only prose for statistics, threshold checks, state queries, comparisons, trend segments, and event-response questions; prose may follow the JSON but the JSON should be enough to grade the answer.\n"
            "- Use ISO timestamps like 2018-01-01T00:00:00Z in final_answer, evidence, and supporting_time_windows.\n"
            "---"
        )

    def _build_task3_analysis_section(self, context_vars: Dict[str, Any]) -> str:
        analysis = context_vars.get("__task3_analysis__") or {}
        if not analysis:
            return ""

        lines = [
            "---",
            "Task-3 question analysis:",
            f"- task_type: {analysis.get('task_type', '')}",
            f"- recommended_answer_mode: {analysis.get('answer_mode', '')}",
            f"- preferred_table_family: {analysis.get('preferred_table_family', '')}",
        ]

        preferred_endpoints = analysis.get("preferred_endpoints") or []
        if preferred_endpoints:
            lines.append(f"- preferred_endpoints: {', '.join(preferred_endpoints)}")

        explicit_variables = analysis.get("explicit_variables") or []
        if explicit_variables:
            lines.append(f"- explicit_variables: {', '.join(explicit_variables)}")

        implicit_variables = analysis.get("implicit_variables") or []
        if implicit_variables:
            lines.append(f"- implicit_variables: {', '.join(implicit_variables)}")

        resolved_variables = analysis.get("resolved_variables") or []
        if resolved_variables:
            lines.append(f"- resolved_variables: {', '.join(resolved_variables)}")

        time_windows = analysis.get("time_windows") or []
        if time_windows:
            for item in time_windows:
                lines.append(
                    f"- time_window[{item.get('name', 'query_window')}]: "
                    f"{item.get('start', '')} -> {item.get('end', '')}"
                )

        metrics = analysis.get("metrics") or []
        if metrics:
            lines.append(f"- requested_metrics: {', '.join(metrics)}")

        conditions = analysis.get("conditions") or []
        if conditions:
            lines.append(f"- explicit_conditions: {'; '.join(conditions)}")

        business_intent = analysis.get("business_intent") or []
        if business_intent:
            lines.append(f"- business_intent: {', '.join(business_intent)}")

        planning = analysis.get("planning") or []
        if planning:
            lines.append("- suggested_plan:")
            for item in planning:
                lines.append(f"  - {item}")

        execution_blueprint = analysis.get("execution_blueprint") or []
        if execution_blueprint:
            lines.append("- execution_blueprint:")
            for item in execution_blueprint:
                lines.append(
                    f"  - step {item.get('step', '?')} [{item.get('stage', 'analysis')}] "
                    f"action={item.get('action', '')}; tool={item.get('tool_name') or 'n/a'}; "
                    f"endpoint={item.get('endpoint') or 'n/a'}"
                )

        lines.extend([
            "- Use this analysis as a constraint for query planning, tool choice, and structured output.",
            "- Follow execution_blueprint as the default execution order unless runtime evidence forces an adjustment.",
            "- If recommended_answer_mode is query, prefer direct homework2 platform endpoint calls before free-form reasoning.",
            "- For point_hourly calls, pass the target variable as params.point_id. Do not use point_name as the only variable parameter.",
            "- If recommended_answer_mode is python, prefer a stable multi-step plan with anchor finding, window construction, intermediate computation, and evidence preservation.",
            "- If recommended_answer_mode is hybrid, retrieve facts first and only then produce constrained business interpretation.",
            "---",
        ])
        return "\n".join(lines)

    def _build_operating_contract(self) -> str:
        return (
            "---\n"
            "Execution contract:\n"
            "- Reuse known context and recent tool evidence before deciding to call another tool.\n"
            "- If the same tool call already failed with the same parameters, change parameters, inspect files, choose another tool, or explain the blocker.\n"
            "- File paths must come from workspace listings, tool outputs, or indexed files. Do not invent file paths.\n"
            "- Tool examples, parameter schema, and skill instructions are hard constraints.\n"
            "- Treat tool failures and missing files as real observations that must affect later decisions.\n"
            "---"
        )

    def _build_tools_section(self, tools: List[Dict]) -> str:
        lines = ["---", "Available tools:"]
        for tool in tools:
            func = tool.get("function", {})
            lines.append(f"- {func.get('name', '')}: {func.get('description', '')}")
            params = func.get("parameters", {})
            properties = params.get("properties") or {}
            for pname, pinfo in properties.items():
                hint = " [file parameter]" if self._is_file_schema(pinfo) else ""
                lines.append(f"  - {pname} ({pinfo.get('type', 'any')}): {pinfo.get('description', '')}{hint}")
            required = params.get("required") or []
            if required:
                lines.append(f"  - required: {', '.join(required)}")
            if tool.get("example"):
                lines.append(f"  - example: {json.dumps(tool['example'], ensure_ascii=False)}")

        lines.extend([
            "",
            "When a tool is needed, output a single JSON code block:",
            "```json",
            '{',
            '  "tool_calls": [',
            '    {',
            '      "name": "tool_name",',
            '      "arguments": {"param": "value"}',
            '    }',
            '  ]',
            '}',
            "```",
            "If no tool is needed, answer directly instead of returning a JSON tool block.",
            "---",
        ])
        return "\n".join(lines)

    def _build_no_tools_section(self) -> str:
        return (
            "---\n"
            "No tools are currently available. Answer directly with the available context and do not invent tool calls.\n"
            "---"
        )

    def _build_workspace_files_section(self, context_vars: Dict[str, Any]) -> str:
        workspace_files = list(context_vars.get("__workspace_files__") or [])
        workspace_files.extend(self._snapshot_workspace_files(limit=self.WORKSPACE_FILE_INDEX_LIMIT))
        if not workspace_files:
            return ""

        section = ["---", "Workspace file index:"]
        seen_paths = set()
        for file_info in workspace_files:
            display_name = (
                file_info.get("filename")
                or file_info.get("display_name")
                or file_info.get("unique_filename")
                or "unknown"
            )
            relative_path = file_info.get("path") or file_info.get("relative_path") or file_info.get("unique_filename") or display_name
            if relative_path in seen_paths:
                continue
            seen_paths.add(relative_path)
            size = file_info.get("file_size", file_info.get("size"))
            suffix = Path(str(relative_path)).suffix or Path(str(display_name)).suffix or "unknown"
            size_text = f", {size} bytes" if size is not None else ""
            section.append(f"- {display_name}: path={relative_path}, suffix={suffix}{size_text}")
        section.append("Use these indexed paths for tool file parameters. If the file is missing, list workspace files first instead of guessing.")
        section.append("---")
        return "\n".join(section)

    def _snapshot_workspace_files(self, limit: int = 80) -> List[Dict[str, Any]]:
        ctx = self.execution_context
        workspace_manager = getattr(ctx, "workspace_manager", None) if ctx else None
        workspace_dir = getattr(workspace_manager, "workspace_dir", None)
        if not workspace_dir:
            return []

        root = Path(workspace_dir)
        if not root.exists():
            return []

        files: List[Dict[str, Any]] = []
        try:
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                if any(part.startswith(".") for part in path.relative_to(root).parts):
                    continue
                stat = path.stat()
                files.append({
                    "filename": path.name,
                    "path": str(path.relative_to(root)).replace("\\", "/"),
                    "size": stat.st_size,
                })
                if len(files) >= limit:
                    break
        except Exception:
            return []
        return files

    def _build_runtime_state_section(self) -> str:
        ctx = self.execution_context
        if not ctx:
            return ""

        lines = [
            "---",
            "Current-round runtime state (used to avoid repeated work and preserve intermediate evidence):",
        ]
        if getattr(ctx, "total_iterations", 0):
            lines.append(f"- current_iteration: {ctx.total_iterations}")

        tool_calls = list(getattr(ctx, "tool_calls", []) or [])
        if tool_calls:
            lines.append("- executed_tool_calls:")
            for call in tool_calls:
                args = self._safe_json(getattr(call, "parameters", {}), limit=260)
                status = getattr(call, "status", "unknown")
                name = getattr(call, "function_name", None) or getattr(call, "tool_name", "unknown")
                detail = ""
                if status != "success" and getattr(call, "error_message", None):
                    detail = f", error={getattr(call, 'error_message')}"
                lines.append(f"  - {name}({args}) -> {status}{detail}")

            signatures = [
                f"{getattr(call, 'function_name', getattr(call, 'tool_name', ''))}:{self._safe_json(getattr(call, 'parameters', {}), limit=200)}"
                for call in tool_calls
            ]
            repeated = [sig for sig, count in Counter(signatures).items() if count >= 2]
            if repeated:
                lines.append("- repeated_call_warning:")
                for sig in repeated:
                    lines.append(f"  - {sig}")

        recent_tool_messages = [
            msg for msg in getattr(self.memory_manager, "messages", [])
            if getattr(msg, "role", None) == "tool"
        ]
        if recent_tool_messages:
            lines.append("- intermediate_results_observed:")
            for msg in recent_tool_messages[-6:]:
                name = getattr(msg, "name", None) or "tool"
                content = str(getattr(msg, "content", "") or "")
                lines.append(f"  - {name}:\n{self._indent(self._short_text(content, 600), 4)}")

        recent_assistant_messages = [
            msg for msg in getattr(self.memory_manager, "messages", [])
            if getattr(msg, "role", None) == "assistant"
        ]
        if recent_assistant_messages:
            lines.append("- latest_reasoning_outputs:")
            for msg in recent_assistant_messages[-3:]:
                summary = self._short_text(getattr(msg, "content", ""), 300)
                if summary:
                    lines.append(f"  - {summary}")

        lines.append("Use the runtime evidence above before issuing another tool call. Do not repeat the same failed request unless parameters or assumptions changed.")
        lines.append("---")
        return "\n".join(lines)

    def _build_external_skills_section(self, context_vars: Dict[str, Any]) -> str:
        external_skills = context_vars.get("__external_skills__") or []
        if not external_skills:
            return ""

        section = ["---", "Loaded external skills:"]
        for skill in external_skills:
            name = skill.get("display_name") or skill.get("name") or skill.get("skill_id")
            version = skill.get("version") or "unknown"
            rel_path = skill.get("relative_path") or ""
            if skill.get("error"):
                section.append(f"- {name} (load failed: {skill.get('error')})")
                continue
            section.append(f"- {name} v{version} (path={rel_path})")
            if skill.get("description"):
                section.append(f"  - description: {skill.get('description')}")
            skill_md = str(skill.get("skill_md") or "")
            if skill_md:
                section.append(f"  - SKILL.md:\n{self._indent(self._short_text(skill_md, self.EXTERNAL_SKILL_BUDGET), 4)}")
        section.append("Follow the corresponding SKILL.md when an external skill is relevant.")
        section.append("---")
        return "\n".join(section)

    def _build_few_shot_section(self) -> str:
        examples = self.agent.prompt_config.few_shot_examples or []
        if not examples:
            return ""

        section = ["---", "Few-shot examples:"]
        for i, example in enumerate(examples, 1):
            section.append(f"[Example {i}]")
            section.append(f"user: {example.user}")
            section.append(f"assistant: {example.assistant}")
        section.append("---")
        return "\n".join(section)

    def _build_memory_messages(self) -> List[Dict]:
        messages: List[Dict] = []
        for msg in self.memory_manager.get_context_for_llm():
            if msg.role == "tool":
                messages.append({
                    "role": "user",
                    "content": f"[{msg.name or 'tool'} result]\n{msg.content}",
                })
            else:
                messages.append({"role": msg.role, "content": msg.content})
        return messages

    def _fit_messages(self, messages: List[Dict], budget: int) -> List[Dict]:
        if budget <= 0:
            return []

        fitted: List[Dict] = []
        used = 0
        for msg in messages:
            cost = self._message_tokens(msg)
            if used + cost <= budget:
                fitted.append(msg)
                used += cost
                continue

            remaining = budget - used
            if remaining < 80:
                continue

            content = msg.get("content", "")
            if self._is_multimodal_content(content):
                trimmed_content = self._trim_multimodal_content(content, remaining)
            else:
                trimmed_content = self._trim_text(content, remaining)
            candidate = {**msg, "content": trimmed_content}
            if self._message_tokens(candidate) <= remaining:
                fitted.append(candidate)
                used += self._message_tokens(candidate)
        return fitted

    def _prompt_budget(self) -> int:
        cfg = getattr(self.agent, "memory_config", None)
        if cfg and getattr(cfg, "strategy", None) == "hierarchical_file":
            return max(self.DEFAULT_PROMPT_BUDGET, cfg.hierarchical_memory_budget_tokens + 9000)
        if cfg and getattr(cfg, "strategy", None) == "buffer":
            return max(8000, cfg.max_tokens + 7000)
        return self.DEFAULT_PROMPT_BUDGET

    def _trim_text(self, text: Any, max_tokens: int) -> str:
        value = str(text or "")
        if estimate_tokens(value) <= max_tokens:
            return value
        max_chars = max(80, max_tokens * 2)
        return value[:max_chars].rstrip() + "..."

    def _trim_multimodal_content(self, content: List[Dict[str, Any]], max_tokens: int) -> List[Dict[str, Any]]:
        if not self._is_multimodal_content(content):
            return content

        remaining = max_tokens
        trimmed: List[Dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text = item.get("text", "")
                text_budget = max(80, remaining)
                trimmed_text = self._trim_text(text, text_budget)
                trimmed.append({**item, "text": trimmed_text})
                remaining -= estimate_tokens(trimmed_text)
            else:
                trimmed.append(item)
                remaining -= 512 if item.get("type") == "image_url" else 64
        return trimmed

    def _is_multimodal_content(self, content: Any) -> bool:
        return isinstance(content, list) and any(
            isinstance(item, dict) and item.get("type") in {"text", "image_url", "input_image"}
            for item in content
        )

    def _extract_text_from_content(self, content: Any) -> str:
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "\n".join(part for part in parts if part)
        return str(content or "")

    def _count_images(self, content: Any) -> int:
        if not isinstance(content, list):
            return 0
        return sum(
            1 for item in content
            if isinstance(item, dict) and item.get("type") in {"image_url", "input_image"}
        )

    def _short_text(self, text: Any, max_chars: int) -> str:
        value = " ".join(str(text or "").split())
        if len(value) <= max_chars:
            return value
        return value[:max_chars].rstrip() + "..."

    def _safe_json(self, value: Any, limit: int = None) -> str:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            text = str(value)
        if limit is not None and len(text) > limit:
            return text[:limit].rstrip() + "..."
        return text

    def _is_file_schema(self, schema: Any) -> bool:
        return isinstance(schema, dict) and (
            schema.get("format") == "binary"
            or schema.get("contentMediaType")
            or schema.get("x-type") == "file"
            or "文件" in str(schema.get("description", ""))
            or "file" in str(schema.get("description", "")).lower()
        )

    def _indent(self, text: str, spaces: int = 2) -> str:
        prefix = " " * spaces
        return "\n".join(prefix + line if line else line for line in str(text or "").splitlines())

    def _message_tokens(self, msg: Dict[str, Any]) -> int:
        content = msg.get("content", "")
        if self._is_multimodal_content(content):
            return estimate_tokens(self._extract_text_from_content(content)) + self._count_images(content) * 512 + 6
        return estimate_tokens(content) + 6

    def _messages_tokens(self, messages: List[Dict[str, Any]]) -> int:
        return sum(self._message_tokens(msg) for msg in messages)
