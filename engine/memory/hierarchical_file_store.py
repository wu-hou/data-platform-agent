"""
File-backed hierarchical memory store.

The store keeps:
- working memory for the current turn/session
- session memory and compact summaries for short-term continuity
- agent memory and case history for long-term reuse
- optional knowledge-layer file discovery from the workspace tree
"""
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from engine.memory.hierarchical_context import MultiLayerContextRetriever
from models.config_agent import MemoryConfig
from models.config_session import Message


AGENT_MEMORY_FILES = {
    "profile.md": "# Agent Profile\n\n## Long-term Behavior\n\n- No stable behavior memory yet.\n",
    "preferences.md": "# Preferences\n\n## User Preferences\n\n- No long-term preferences yet.\n",
    "procedures.md": "# Procedures\n\n## Proven Workflows\n\n- No stable workflow yet.\n",
    "facts.md": "# Facts\n\n## Stable Facts\n\n- No stable facts yet.\n",
}

SESSION_MEMORY_FILES = {
    "working.md": (
        "# Working Memory\n\n"
        "## Current Goal\n\n- Waiting for the next user request.\n\n"
        "## Active Constraints\n\n- No temporary constraints yet.\n\n"
        "## Latest Decisions\n\n- No recent decisions yet.\n\n"
        "## Next Actions\n\n- Continue the current task based on fresh evidence.\n"
    ),
    "session.md": (
        "# Session Memory\n\n"
        "## Session Objective\n\n- No session objective yet.\n\n"
        "## Confirmed Requirements\n\n- No confirmed requirements yet.\n\n"
        "## Important Decisions\n\n- No important decisions yet.\n\n"
        "## Open Threads\n\n- No pending thread yet.\n"
    ),
    "session_compact.md": "# Session Compact\n\nNo compact summary yet.\n",
}


class HierarchicalFileStore:
    """Read/write helper for hierarchical file memory."""

    def __init__(self, agent_id: str, session_id: str, base_dir: Optional[str] = None):
        self.agent_id = agent_id
        self.session_id = session_id
        self.base_dir = Path(base_dir or settings.workspace_base_dir).resolve()
        self.agent_dir = self.base_dir / agent_id
        self.agent_memory_dir = self.agent_dir / "_agent_memory"
        self.session_dir = self.agent_dir / session_id
        self.session_memory_dir = self.session_dir / "memory"
        self.session_workspace_dir = self.session_dir / "workspace"
        self.agent_index_file = self.agent_memory_dir / "index.json"
        self.session_index_file = self.session_memory_dir / "index.json"
        self.compact_log_file = self.agent_memory_dir / "compact.log"
        self.session_case_file = self.session_memory_dir / "session_cases.jsonl"
        self.agent_case_file = self.agent_memory_dir / "agent_cases.jsonl"
        self.context_retriever = MultiLayerContextRetriever(self)

    def ensure(self) -> None:
        self.agent_memory_dir.mkdir(parents=True, exist_ok=True)
        self.session_memory_dir.mkdir(parents=True, exist_ok=True)
        self.session_workspace_dir.mkdir(parents=True, exist_ok=True)
        for filename, content in AGENT_MEMORY_FILES.items():
            self._ensure_file(self.agent_memory_dir / filename, content)
        for filename, content in SESSION_MEMORY_FILES.items():
            self._ensure_file(self.session_memory_dir / filename, content)
        self._ensure_json(self.agent_index_file, self._default_agent_index())
        self._ensure_json(self.session_index_file, self._default_session_index())

    def build_context(self, config: MemoryConfig) -> str:
        self.ensure()
        return self.context_retriever.build_context([], config)

    def build_context_for_messages(self, messages: List[Message], config: MemoryConfig) -> str:
        self.ensure()
        return self.context_retriever.build_context(messages, config)

    def update_after_turn(self, messages: List[Message], config: MemoryConfig) -> Dict[str, Any]:
        self.ensure()
        recent_user = self._latest_user_text(messages)
        recent_assistant = self._latest_assistant_text(messages)
        turn_count = self._count_user_turns(messages)

        events: Dict[str, Any] = {
            "working_compacted": False,
            "session_compacted": False,
            "agent_promoted": False,
            "session_case_written": False,
            "agent_case_written": False,
        }

        if config.hierarchical_enable_working_memory:
            self._write(
                self.session_memory_dir / "working.md",
                self._build_working_memory(recent_user, recent_assistant, messages),
            )
            if self._is_compact_turn(turn_count, config.hierarchical_working_compact_turns):
                events["working_compacted"] = True

        if config.hierarchical_enable_session_memory:
            self._write(self.session_memory_dir / "session.md", self._build_session_memory(messages))
            if self._is_compact_turn(turn_count, config.hierarchical_session_compact_turns):
                self._write(
                    self.session_memory_dir / "session_compact.md",
                    self._build_session_compact(messages),
                )
                events["session_compacted"] = True

        case_record = self._build_case_record(messages)
        if case_record:
            self._append_jsonl(self.session_case_file, case_record)
            events["session_case_written"] = True
            if config.hierarchical_enable_agent_memory:
                self._append_jsonl(self.agent_case_file, case_record)
                events["agent_case_written"] = True

        if (
            config.hierarchical_enable_agent_memory
            and config.hierarchical_promotion_policy != "off"
            and self._should_promote(recent_user, config.hierarchical_promotion_policy)
        ):
            self._append_unique(self.agent_memory_dir / "preferences.md", f"- {recent_user}")
            events["agent_promoted"] = True

        self._update_indexes(turn_count, events)
        return events

    def compact_agent_if_needed(self, config: MemoryConfig) -> None:
        if not config.hierarchical_auto_compact or not config.hierarchical_enable_agent_memory:
            return

        index = self._read_json(self.agent_index_file, self._default_agent_index())
        session_compacts = int(index.get("session_compact_count", 0))
        last_agent_compact = int(index.get("last_agent_compact_at_session_compact", 0))
        if session_compacts - last_agent_compact < config.hierarchical_agent_compact_sessions:
            return

        for filename in ("preferences.md", "procedures.md", "facts.md"):
            self._dedupe_bullets(self.agent_memory_dir / filename)

        index["last_agent_compact_at_session_compact"] = session_compacts
        index["updated_at"] = datetime.utcnow().isoformat()
        self._write_json(self.agent_index_file, index)
        self._append_log(f"agent compact after {session_compacts} session compacts")

    def load_case_records(self, scope: str) -> List[Dict[str, Any]]:
        file_path = self.session_case_file if scope == "session" else self.agent_case_file
        return self._read_jsonl(file_path)

    def discover_knowledge_files(self, config: MemoryConfig) -> List[Path]:
        roots = [self.session_workspace_dir, self.agent_dir]
        preferred_dirs = set(MultiLayerContextRetriever.DEFAULT_DISCOVERY_DIRS)
        preferred_keywords = tuple(MultiLayerContextRetriever.DEFAULT_DISCOVERY_KEYWORDS)
        file_patterns = MultiLayerContextRetriever.DEFAULT_FILE_PATTERNS
        candidates: List[Path] = []
        seen = set()

        for root in roots:
            if not root.exists():
                continue
            for pattern in file_patterns:
                for path in root.rglob(pattern):
                    if not path.is_file():
                        continue
                    rel = str(path.relative_to(root)).replace("\\", "/")
                    rel_lower = rel.lower()
                    if rel_lower in seen:
                        continue
                    parts_lower = [part.lower() for part in path.relative_to(root).parts]
                    if any(part.startswith(".") for part in parts_lower if part != ".skills"):
                        continue
                    if (
                        any(part in preferred_dirs for part in parts_lower)
                        or any(keyword in rel_lower for keyword in preferred_keywords)
                    ):
                        candidates.append(path)
                        seen.add(rel_lower)
        return candidates[: max(5, config.hierarchical_knowledge_recall_limit * 6)]

    def _build_working_memory(self, recent_user: str, recent_assistant: str, messages: List[Message]) -> str:
        tool_names = []
        observations = []
        for msg in messages[-12:]:
            if msg.role == "tool":
                if msg.name:
                    tool_names.append(msg.name)
                line = self._extract_observation_line(msg)
                if line:
                    observations.append(line)
        tools = ", ".join(dict.fromkeys(tool_names)) or "none"
        observation_text = "\n".join(f"- {item}" for item in observations[-5:]) or "- no tool evidence yet"
        return f"""# Working Memory

## Current Goal

- {recent_user or "Waiting for user input."}

## Active Constraints

- Follow the current user request and keep answers grounded in real evidence.

## Latest Decisions

- Latest assistant output summary: {self._shorten(recent_assistant, 500) or "none"}

## Recent Tool Activity

- tools_used: {tools}
{observation_text}

## Next Actions

- Continue from current evidence instead of repeating the same failed query blindly.
"""

    def _build_session_memory(self, messages: List[Message]) -> str:
        first_user = self._first_user_text(messages)
        latest_user = self._latest_user_text(messages)
        latest_assistant = self._latest_assistant_text(messages)
        decisions = self._extract_decision_lines(messages)
        decision_text = "\n".join(f"- {item}" for item in decisions[-8:]) or "- no confirmed requirements yet"
        return f"""# Session Memory

## Session Objective

- {first_user or latest_user or "No session objective yet."}

## Confirmed Requirements

{decision_text}

## Important Decisions

- Latest assistant output: {self._shorten(latest_assistant, 700) or "none"}

## Open Threads

- Latest user request: {latest_user or "none"}
"""

    def _build_session_compact(self, messages: List[Message]) -> str:
        turns = self._turn_summaries(messages)
        compact_lines = "\n".join(f"- {line}" for line in turns[-20:]) or "- nothing to compact yet"
        return f"""# Session Compact

## Compact Summary

{compact_lines}

## Updated At

- {datetime.utcnow().isoformat()}
"""

    def _build_case_record(self, messages: List[Message]) -> Optional[Dict[str, Any]]:
        question = self._latest_user_text(messages)
        if not question:
            return None
        latest_answer = self._latest_assistant_text(messages)
        tool_names = [msg.name for msg in messages if msg.role == "tool" and msg.name]
        observation_lines = [
            self._extract_observation_line(msg)
            for msg in messages
            if msg.role == "tool"
        ]
        observation_lines = [line for line in observation_lines if line]
        return {
            "turn_id": f"{self.session_id}:{self._count_user_turns(messages)}",
            "agent_id": self.agent_id,
            "session_id": self.session_id,
            "question": self._shorten(question, 500),
            "answer_summary": self._shorten(latest_answer, 700),
            "observation_summary": self._shorten(" | ".join(observation_lines[-6:]), 900),
            "tool_names": list(dict.fromkeys(tool_names))[:10],
            "created_at": datetime.utcnow().isoformat(),
        }

    def _extract_decision_lines(self, messages: List[Message]) -> List[str]:
        keywords = ("需要", "必须", "不要", "保留", "开启", "关闭", "优化", "修复", "配置")
        lines: List[str] = []
        for msg in messages:
            if msg.role != "user":
                continue
            text = self._message_text(msg)
            if any(keyword in text for keyword in keywords):
                lines.append(self._shorten(text, 220))
        return lines

    def _turn_summaries(self, messages: List[Message]) -> List[str]:
        summaries: List[str] = []
        current_user = ""
        last_assistant = ""
        for msg in messages:
            if msg.role == "user":
                if current_user:
                    summaries.append(
                        f"user: {self._shorten(current_user, 180)} ; assistant: {self._shorten(last_assistant, 220)}"
                    )
                current_user = self._message_text(msg)
                last_assistant = ""
            elif msg.role == "assistant":
                last_assistant = self._message_text(msg)
        if current_user:
            summaries.append(
                f"user: {self._shorten(current_user, 180)} ; assistant: {self._shorten(last_assistant, 220)}"
            )
        return summaries

    def _should_promote(self, text: str, policy: str) -> bool:
        if not text:
            return False
        conservative_keywords = ("以后", "记住", "不要", "必须", "一定", "偏好", "默认")
        standard_keywords = conservative_keywords + ("希望", "需要", "保持")
        keywords = conservative_keywords if policy == "conservative" else standard_keywords
        return any(keyword in text for keyword in keywords)

    def _is_compact_turn(self, turn_count: int, interval: int) -> bool:
        if turn_count <= 0 or interval <= 0:
            return False
        return turn_count >= interval and turn_count % interval == 0

    def _update_indexes(self, turn_count: int, events: Dict[str, Any]) -> None:
        session_index = self._read_json(self.session_index_file, self._default_session_index())
        session_index.update({
            "turn_count": turn_count,
            "updated_at": datetime.utcnow().isoformat(),
            "last_events": events,
        })
        self._write_json(self.session_index_file, session_index)

        agent_index = self._read_json(self.agent_index_file, self._default_agent_index())
        if events.get("session_compacted"):
            agent_index["session_compact_count"] = int(agent_index.get("session_compact_count", 0)) + 1
        if events.get("agent_promoted"):
            agent_index["promotion_count"] = int(agent_index.get("promotion_count", 0)) + 1
        agent_index["updated_at"] = datetime.utcnow().isoformat()
        self._write_json(self.agent_index_file, agent_index)

    def _message_text(self, msg: Message) -> str:
        content = msg.content
        if isinstance(content, list):
            return " ".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ).strip()
        return str(content or "").strip()

    def _latest_user_text(self, messages: List[Message]) -> str:
        for msg in reversed(messages):
            if msg.role == "user":
                return self._message_text(msg)
        return ""

    def _first_user_text(self, messages: List[Message]) -> str:
        for msg in messages:
            if msg.role == "user":
                return self._message_text(msg)
        return ""

    def _latest_assistant_text(self, messages: List[Message]) -> str:
        for msg in reversed(messages):
            if msg.role == "assistant":
                return self._message_text(msg)
        return ""

    def _count_user_turns(self, messages: List[Message]) -> int:
        return sum(1 for msg in messages if msg.role == "user")

    def _shorten(self, text: str, limit: int) -> str:
        text = " ".join(str(text or "").split())
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "..."

    def _extract_observation_line(self, msg: Message) -> str:
        tool_name = msg.name or "tool"
        text = self._message_text(msg)
        if not text:
            return ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        first_line = lines[0] if lines else text
        first_line = re.sub(r"\s+", " ", first_line)
        return f"{tool_name}: {self._shorten(first_line, 180)}"

    def _append_unique(self, file_path: Path, bullet: str) -> None:
        content = self._read(file_path)
        if bullet in content:
            return
        self._write(file_path, content.rstrip() + f"\n{bullet}\n")

    def _append_jsonl(self, file_path: Path, record: Dict[str, Any]) -> None:
        existing = self._read_jsonl(file_path)
        signature = (
            record.get("question"),
            record.get("answer_summary"),
            tuple(record.get("tool_names") or []),
        )
        for item in reversed(existing[-10:]):
            candidate = (
                item.get("question"),
                item.get("answer_summary"),
                tuple(item.get("tool_names") or []),
            )
            if candidate == signature:
                return
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _read_jsonl(self, file_path: Path) -> List[Dict[str, Any]]:
        try:
            records: List[Dict[str, Any]] = []
            for line in file_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict):
                    records.append(data)
            return records
        except FileNotFoundError:
            return []
        except Exception:
            return []

    def _dedupe_bullets(self, file_path: Path) -> None:
        content = self._read(file_path)
        seen = set()
        result = []
        for line in content.splitlines():
            normalized = line.strip()
            if normalized.startswith("- "):
                if normalized in seen:
                    continue
                seen.add(normalized)
            result.append(line)
        self._write(file_path, "\n".join(result).rstrip() + "\n")

    def _ensure_file(self, file_path: Path, content: str) -> None:
        if not file_path.exists():
            self._write(file_path, content)

    def _ensure_json(self, file_path: Path, data: Dict[str, Any]) -> None:
        if not file_path.exists():
            self._write_json(file_path, data)

    def _read(self, file_path: Path) -> str:
        try:
            return file_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def _write(self, file_path: Path, content: str) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    def _read_json(self, file_path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            return default.copy()

    def _write_json(self, file_path: Path, data: Dict[str, Any]) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _append_log(self, text: str) -> None:
        self.compact_log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.compact_log_file.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.utcnow().isoformat()}] {text}\n")

    def _default_agent_index(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "session_compact_count": 0,
            "promotion_count": 0,
            "last_agent_compact_at_session_compact": 0,
        }

    def _default_session_index(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "session_id": self.session_id,
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "turn_count": 0,
            "last_events": {},
        }
