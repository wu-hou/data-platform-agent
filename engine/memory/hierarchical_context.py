"""
Utilities for multi-layer context recall.

This module implements the recall -> ranking/compression -> prompt assembly flow
required by the homework's multi-layer context mechanism.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from engine.memory.utils import estimate_tokens


@dataclass
class ContextSnippet:
    layer: str
    title: str
    content: str
    priority: float
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def render(self) -> str:
        header = f"### {self.title}"
        meta_parts = []
        if self.layer:
            meta_parts.append(f"layer={self.layer}")
        if self.source:
            meta_parts.append(f"source={self.source}")
        if meta_parts:
            header += f" ({', '.join(meta_parts)})"
        return f"{header}\n{self.content.strip()}"


class MultiLayerContextRetriever:
    """Recall and compress useful context snippets across memory layers."""

    DEFAULT_DISCOVERY_DIRS = ("knowledge", "metadata", "schemas", "docs", ".skills")
    DEFAULT_DISCOVERY_KEYWORDS = (
        "skill",
        "schema",
        "metadata",
        "field",
        "table",
        "dataset",
        "datalake",
        "lake",
        "energy",
        "price",
        "forecast",
        "anomaly",
        "report",
    )
    DEFAULT_FILE_PATTERNS = ("*.md", "*.txt", "*.json", "*.yaml", "*.yml", "*.csv")

    def __init__(self, store: Any):
        self.store = store

    def build_context(self, messages: List[Any], config: Any) -> str:
        query = self._latest_user_text(messages)
        snippets: List[ContextSnippet] = []
        snippets.extend(self._recall_memory_layers(config))
        snippets.extend(self._recall_case_layers(query, config))
        snippets.extend(self._recall_knowledge_layers(query, config))

        ranked = self._rank_snippets(snippets, query)
        selected = self._select_snippets(ranked, config.hierarchical_memory_budget_tokens)
        if not selected:
            return ""

        return (
            "The following context was recalled by the multi-layer memory mechanism. "
            "Use it to understand the data lake, user intent, prior cases, and the "
            "current session. When conflicts exist, prefer the current user request, "
            "fresh tool evidence, and higher-priority layers.\n\n"
            + "\n\n".join(snippet.render() for snippet in selected)
        )

    def _recall_memory_layers(self, config: Any) -> List[ContextSnippet]:
        snippets: List[ContextSnippet] = []
        if config.hierarchical_enable_working_memory:
            text = self.store._read(self.store.session_memory_dir / "working.md")
            if text.strip():
                snippets.append(
                    ContextSnippet(
                        layer="working_memory",
                        title="Current Working Memory",
                        content=self._compress_text(text, 700, ""),
                        priority=5.0,
                        source="memory/working.md",
                    )
                )

        if config.hierarchical_enable_session_memory:
            session_text = self.store._read(self.store.session_memory_dir / "session.md")
            if session_text.strip():
                snippets.append(
                    ContextSnippet(
                        layer="session_memory",
                        title="Current Session Memory",
                        content=self._compress_text(session_text, 900, ""),
                        priority=4.0,
                        source="memory/session.md",
                    )
                )
            compact_text = self.store._read(self.store.session_memory_dir / "session_compact.md")
            if compact_text.strip() and "No compact summary yet." not in compact_text:
                snippets.append(
                    ContextSnippet(
                        layer="session_compact",
                        title="Session Compact Summary",
                        content=self._compress_text(compact_text, 650, ""),
                        priority=3.0,
                        source="memory/session_compact.md",
                    )
                )

        if config.hierarchical_enable_agent_memory:
            agent_parts = []
            for filename in ("profile.md", "preferences.md", "procedures.md", "facts.md"):
                text = self.store._read(self.store.agent_memory_dir / filename)
                if text.strip():
                    agent_parts.append((filename, text))
            if agent_parts:
                joined = "\n\n".join(
                    f"## {filename}\n{text.strip()}" for filename, text in agent_parts
                )
                snippets.append(
                    ContextSnippet(
                        layer="agent_memory",
                        title="Long-Term Agent Memory",
                        content=self._compress_text(joined, 1200, ""),
                        priority=2.5,
                        source="_agent_memory/*.md",
                    )
                )
        return snippets

    def _recall_case_layers(self, query: str, config: Any) -> List[ContextSnippet]:
        snippets: List[ContextSnippet] = []
        session_limit = max(0, int(getattr(config, "hierarchical_session_case_recall_limit", 0)))
        agent_limit = max(0, int(getattr(config, "hierarchical_agent_case_recall_limit", 0)))

        if session_limit:
            for record in self._top_case_records(
                self.store.load_case_records("session"),
                query,
                session_limit,
            ):
                snippets.append(
                    ContextSnippet(
                        layer="session_case",
                        title=f"Similar Session Case: {self._shorten(record.get('question', ''), 120)}",
                        content=self._render_case_record(record),
                        priority=4.2,
                        source="memory/session_cases.jsonl",
                        metadata={"record_id": record.get("turn_id")},
                    )
                )

        if agent_limit:
            for record in self._top_case_records(
                self.store.load_case_records("agent"),
                query,
                agent_limit,
            ):
                snippets.append(
                    ContextSnippet(
                        layer="agent_case",
                        title=f"Historical Similar Case: {self._shorten(record.get('question', ''), 120)}",
                        content=self._render_case_record(record),
                        priority=3.4,
                        source="_agent_memory/agent_cases.jsonl",
                        metadata={"record_id": record.get("turn_id")},
                    )
                )

        return snippets

    def _recall_knowledge_layers(self, query: str, config: Any) -> List[ContextSnippet]:
        limit = max(0, int(getattr(config, "hierarchical_knowledge_recall_limit", 0)))
        if not limit:
            return []

        snippets: List[ContextSnippet] = []
        max_chars = max(600, int(getattr(config, "hierarchical_knowledge_max_chars", 4000)))
        for file_path in self.store.discover_knowledge_files(config):
            structured = self._structured_knowledge_snippets(file_path, query, max_chars)
            if structured:
                snippets.extend(structured)
                continue

            text = self._read_text_file(file_path)
            if not text:
                continue
            compressed = self._compress_text(text, max_chars, query)
            if not compressed.strip():
                continue
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Knowledge File: {file_path.name}",
                    content=compressed,
                    priority=2.2,
                    source=self._safe_relative(file_path),
                    metadata={"kind": "raw_knowledge_file"},
                )
            )

        ranked = self._rank_snippets(self._dedupe_snippets(snippets), query)
        return self._limit_knowledge_snippets(ranked, limit)

    def _rank_snippets(self, snippets: Iterable[ContextSnippet], query: str) -> List[ContextSnippet]:
        ranked: List[ContextSnippet] = []
        for snippet in snippets:
            routing_bonus = 0.0
            kind = snippet.metadata.get("kind")
            if kind in {
                "routing_rule",
                "routing_summary",
                "table_family",
                "variable_match",
                "variable_summary",
                "endpoint_match",
                "exact_variable_match",
            }:
                routing_bonus += 0.65
            if kind == "exact_variable_match":
                routing_bonus += 1.1
            if kind == "routing_summary":
                routing_bonus += 0.55
            if kind == "variable_summary":
                routing_bonus += 0.45
            if snippet.metadata.get("query_type_match"):
                routing_bonus += 0.45
            if snippet.metadata.get("variable_match"):
                routing_bonus += 0.35
            if snippet.metadata.get("endpoint_match"):
                routing_bonus += 0.25
            snippet.score = (
                snippet.priority
                + routing_bonus
                + self._similarity(query, snippet.content + "\n" + snippet.title)
            )
            ranked.append(snippet)
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked

    def _dedupe_snippets(self, snippets: Iterable[ContextSnippet]) -> List[ContextSnippet]:
        unique: Dict[tuple[str, str, str, str], ContextSnippet] = {}
        for snippet in snippets:
            normalized = " ".join(str(snippet.content or "").split())
            key = (snippet.layer, snippet.title, snippet.source, normalized)
            current = unique.get(key)
            if current is None or snippet.priority > current.priority:
                unique[key] = snippet
        return list(unique.values())

    def _limit_knowledge_snippets(self, snippets: List[ContextSnippet], limit: int) -> List[ContextSnippet]:
        if len(snippets) <= limit:
            return snippets

        selected: List[ContextSnippet] = []

        def pick_one(kind: Optional[str] = None, *, query_type_match: Optional[bool] = None) -> None:
            for snippet in snippets:
                if snippet in selected:
                    continue
                if kind is not None and snippet.metadata.get("kind") != kind:
                    continue
                if query_type_match is not None and bool(snippet.metadata.get("query_type_match")) != query_type_match:
                    continue
                selected.append(snippet)
                return

        pick_one("exact_variable_match")
        pick_one("variable_summary")
        pick_one("routing_summary")
        pick_one("table_family", query_type_match=True)
        pick_one("routing_rule", query_type_match=True)
        pick_one("endpoint_match")

        for snippet in snippets:
            if snippet in selected:
                continue
            selected.append(snippet)
            if len(selected) >= limit:
                break

        return selected[:limit]

    def _select_snippets(self, snippets: List[ContextSnippet], budget_tokens: int) -> List[ContextSnippet]:
        used = 0
        selected: List[ContextSnippet] = []
        quotas = [
            {"kind": "exact_variable_match", "limit": 1},
            {"kind": "variable_summary", "limit": 1},
            {"kind": "routing_summary", "limit": 1},
            {"kind": "table_family", "limit": 1, "query_type_match": True},
            {"kind": "endpoint_match", "limit": 1},
        ]

        for quota in quotas:
            picked = 0
            for snippet in snippets:
                if snippet in selected:
                    continue
                if snippet.metadata.get("kind") != quota["kind"]:
                    continue
                if quota.get("query_type_match") is True and not snippet.metadata.get("query_type_match"):
                    continue
                used = self._try_append_snippet(selected, snippet, used, budget_tokens)
                if snippet in selected:
                    picked += 1
                if picked >= quota["limit"]:
                    break

        for snippet in snippets:
            if snippet in selected:
                continue
            used = self._try_append_snippet(selected, snippet, used, budget_tokens)
        return selected

    def _try_append_snippet(
        self,
        selected: List[ContextSnippet],
        snippet: ContextSnippet,
        used: int,
        budget_tokens: int,
    ) -> int:
        rendered = snippet.render()
        cost = estimate_tokens(rendered)
        if used + cost <= budget_tokens:
            selected.append(snippet)
            return used + cost

        remaining = budget_tokens - used
        if remaining < 120:
            return used

        trimmed = self._compress_text(snippet.content, remaining * 2, "")
        candidate = ContextSnippet(
            layer=snippet.layer,
            title=snippet.title,
            content=trimmed,
            priority=snippet.priority,
            source=snippet.source,
            metadata=snippet.metadata,
            score=snippet.score,
        )
        candidate_cost = estimate_tokens(candidate.render())
        if candidate_cost <= remaining:
            selected.append(candidate)
            return used + candidate_cost
        return used

    def _top_case_records(self, records: List[Dict[str, Any]], query: str, limit: int) -> List[Dict[str, Any]]:
        scored: List[tuple[float, Dict[str, Any]]] = []
        for record in records:
            question = str(record.get("question", "") or "")
            answer = str(record.get("answer_summary", "") or "")
            observation = str(record.get("observation_summary", "") or "")
            score = self._similarity(query, "\n".join([question, answer, observation]))
            if score <= 0 and query:
                continue
            scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:limit]]

    def _render_case_record(self, record: Dict[str, Any]) -> str:
        lines = [
            f"- question: {record.get('question', '')}",
            f"- answer_summary: {record.get('answer_summary', '')}",
        ]
        tools = record.get("tool_names") or []
        if tools:
            lines.append(f"- tool_names: {', '.join(str(tool) for tool in tools[:8])}")
        if record.get("observation_summary"):
            lines.append(f"- observation_summary: {record.get('observation_summary')}")
        if record.get("created_at"):
            lines.append(f"- created_at: {record.get('created_at')}")
        return "\n".join(lines)

    def _compress_text(self, text: str, max_chars: int, query: str) -> str:
        normalized = str(text or "").strip()
        if not normalized:
            return ""
        if len(normalized) <= max_chars:
            return normalized

        query_tokens = self._tokenize(query)
        explicit_variables = {item.lower() for item in self._extract_explicit_variables(query)}
        lines = [line.rstrip() for line in normalized.splitlines() if line.strip()]
        if not lines:
            return normalized[:max_chars]

        scored_lines = []
        for idx, line in enumerate(lines):
            score = 0.0
            line_tokens = self._tokenize(line)
            if query_tokens and line_tokens:
                overlap = len(query_tokens & line_tokens)
                union = len(query_tokens | line_tokens) or 1
                score += overlap / union
            line_lower = line.lower()
            if explicit_variables and any(name in line_lower for name in explicit_variables):
                score += 1.2
            if "preferred_table_family" in line or "preferred_endpoint" in line:
                score += 0.45
            if "semantic_family" in line or "preferred_table_family" in line:
                score += 0.18
            if "point_name:" in line or "exact_variable:" in line or "pattern:" in line:
                score += 0.14
            if line.startswith("#"):
                score += 0.18
            if line.startswith("- "):
                score += 0.08
            scored_lines.append((score, idx, line))

        picked_indices = set()
        for _, idx, _ in sorted(scored_lines, key=lambda item: item[0], reverse=True):
            picked_indices.add(idx)
            if len(picked_indices) >= max(8, max_chars // 120):
                break

        if not picked_indices:
            picked_indices = set(range(min(len(lines), max(3, max_chars // 120))))

        ordered = [lines[idx] for idx in sorted(picked_indices)]
        combined = "\n".join(ordered)
        if len(combined) <= max_chars:
            return combined
        return combined[:max_chars].rstrip() + "..."

    def _similarity(self, query: str, text: str) -> float:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return 0.0
        text_tokens = self._tokenize(text)
        if not text_tokens:
            return 0.0
        overlap = len(query_tokens & text_tokens)
        union = len(query_tokens | text_tokens) or 1
        score = overlap / union
        if query and query in text:
            score += 0.35
        return score

    def _tokenize(self, text: str) -> set[str]:
        tokens = re.findall(r"[\u4e00-\u9fffA-Za-z0-9_]+", str(text or "").lower())
        return {token for token in tokens if len(token) > 1}

    def _read_text_file(self, path: Path) -> str:
        try:
            if path.suffix.lower() == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                return json.dumps(data, ensure_ascii=False, indent=2)
            return path.read_text(encoding="utf-8")
        except Exception:
            return ""

    def _structured_knowledge_snippets(self, path: Path, query: str, max_chars: int) -> List[ContextSnippet]:
        name = path.name.lower()
        if name == "variable_catalog.json":
            return self._variable_catalog_snippets(path, query)
        if name == "benchmark_points.json":
            return self._benchmark_point_snippets(path, query)
        if name == "table_catalog.json":
            return self._table_catalog_snippets(path, query)
        if name == "endpoint_catalog.json":
            return self._endpoint_catalog_snippets(path, query)
        if name == "query_playbook.md":
            return self._query_playbook_snippets(path, query, max_chars)
        return []

    def _variable_catalog_snippets(self, path: Path, query: str) -> List[ContextSnippet]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []

        matched_items: List[tuple[float, Dict[str, Any]]] = []
        for item in data.get("variables", []):
            bonus = self._pattern_match_bonus(query, str(item.get("pattern", "")))
            if bonus <= 0:
                continue
            matched_items.append((bonus, item))

        if not matched_items:
            return []

        matched_items.sort(key=lambda item: item[0], reverse=True)
        snippets: List[ContextSnippet] = []
        summary_lines = []
        for bonus, item in matched_items[:3]:
            summary_lines.extend(
                [
                    f"- pattern: {item.get('pattern', '')}",
                    f"  semantic_family: {item.get('semantic_family', '')}",
                    f"  preferred_table_family: {item.get('preferred_table_family', '')}",
                    f"  analysis_roles: {', '.join(item.get('analysis_roles', []))}",
                ]
            )
        snippets.append(
            ContextSnippet(
                layer="knowledge",
                title="Variable Family Routing",
                content="\n".join(summary_lines),
                priority=4.1,
                source=self._safe_relative(path),
                metadata={
                    "kind": "variable_summary",
                    "variable_match": True,
                },
            )
        )

        for bonus, item in matched_items[:2]:
            pattern = str(item.get("pattern", ""))
            text = "\n".join(
                [
                    f"- pattern: {pattern}",
                    f"- semantic_family: {item.get('semantic_family', '')}",
                    f"- data_type: {item.get('data_type', '')}",
                    f"- meaning: {item.get('meaning', '')}",
                    f"- analysis_roles: {', '.join(item.get('analysis_roles', []))}",
                    f"- preferred_table_family: {item.get('preferred_table_family', '')}",
                ]
            )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Variable Pattern: {pattern}",
                    content=text,
                    priority=3.2 + bonus,
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "variable_match",
                        "variable_match": True,
                    },
                )
            )
        return snippets

    def _benchmark_point_snippets(self, path: Path, query: str) -> List[ContextSnippet]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []

        explicit_variables = {item.lower() for item in self._extract_explicit_variables(query)}
        query_lower = query.lower()
        matched_points: List[tuple[float, Dict[str, Any]]] = []
        for item in data.get("points", []):
            name = str(item.get("name", ""))
            aliases = item.get("aliases", [])
            exact_match = name.lower() in explicit_variables
            alias_match = any(str(alias).lower() in query_lower for alias in aliases)
            score = 0.0
            if exact_match:
                score += 2.5
            if alias_match:
                score += 1.2
            score += self._similarity(
                query,
                " ".join(
                    [
                        name,
                        str(item.get("semantic_family", "")),
                        str(item.get("entity", "")),
                        " ".join(str(alias) for alias in aliases),
                    ]
                ),
            )
            if score <= 0:
                continue
            matched_points.append((score, item))

        if not matched_points:
            return []

        matched_points.sort(key=lambda item: item[0], reverse=True)
        snippets: List[ContextSnippet] = []
        exact_matches = [
            item for _, item in matched_points if str(item.get("name", "")).lower() in explicit_variables
        ]
        if exact_matches:
            summary_lines = []
            for item in exact_matches[:4]:
                summary_lines.extend(
                    [
                        f"- exact_variable: {item.get('name', '')}",
                        f"  semantic_family: {item.get('semantic_family', '')}",
                        f"  entity: {item.get('entity', '')}",
                        f"  preferred_table_family: {item.get('preferred_table_family', '')}",
                    ]
                )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title="Resolved Query Variables",
                    content="\n".join(summary_lines),
                    priority=4.8,
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "exact_variable_match",
                        "variable_match": True,
                    },
                )
            )

        for score, item in matched_points[:3]:
            name = str(item.get("name", ""))
            aliases = item.get("aliases", [])
            text = "\n".join(
                [
                    f"- point_name: {name}",
                    f"- semantic_family: {item.get('semantic_family', '')}",
                    f"- entity: {item.get('entity', '')}",
                    f"- meaning: {item.get('meaning', '')}",
                    f"- aliases: {', '.join(aliases)}",
                    f"- preferred_table_family: {item.get('preferred_table_family', '')}",
                ]
            )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Benchmark Point: {name}",
                    content=text,
                    priority=4.1 if name.lower() in explicit_variables else 3.0 + min(score, 1.2),
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "variable_match",
                        "variable_match": True,
                    },
                )
            )
        return snippets

    def _table_catalog_snippets(self, path: Path, query: str) -> List[ContextSnippet]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []

        query_type = self._infer_query_type(query)
        snippets: List[ContextSnippet] = []
        matched_families: List[Dict[str, Any]] = []
        for item in data.get("table_families", []):
            patterns = item.get("question_patterns", [])
            query_type_match = query_type in patterns if query_type else False
            typical_fields = ", ".join(field.get("name", "") for field in item.get("typical_fields", []))
            interfaces = ", ".join(item.get("preferred_interfaces", []))
            if query_type_match:
                matched_families.append(item)
            text = "\n".join(
                [
                    f"- table_family: {item.get('table_family', '')}",
                    f"- purpose: {item.get('purpose', '')}",
                    f"- typical_fields: {typical_fields}",
                    f"- question_patterns: {', '.join(patterns)}",
                    f"- preferred_interfaces: {interfaces}",
                ]
            )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Table Family: {item.get('table_family', '')}",
                    content=text,
                    priority=3.4 if query_type_match else 2.5,
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "table_family",
                        "query_type_match": query_type_match,
                    },
                )
            )

        if matched_families:
            summary_lines = [f"- inferred_query_type: {query_type}"]
            for item in matched_families[:3]:
                summary_lines.extend(
                    [
                        f"- preferred_table_family: {item.get('table_family', '')}",
                        f"  preferred_interfaces: {', '.join(item.get('preferred_interfaces', []))}",
                        f"  purpose: {item.get('purpose', '')}",
                    ]
                )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title="Routing Summary",
                    content="\n".join(summary_lines),
                    priority=4.2,
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "routing_summary",
                        "query_type_match": True,
                    },
                )
            )
        return snippets

    def _endpoint_catalog_snippets(self, path: Path, query: str) -> List[ContextSnippet]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []

        query_lower = query.lower()
        query_type = self._infer_query_type(query)
        type_to_endpoints = {
            "single-variable stat": {"point_hourly", "latest"},
            "comparison": {"point_hourly", "latest"},
            "state query": {"latest", "point_hourly"},
            "trend": {"point_hourly", "anomalies"},
            "business explanation": {"daily_report", "advice", "energy_value", "prices"},
        }

        snippets: List[ContextSnippet] = []
        for item in data.get("endpoints", []):
            best_for = item.get("best_for", [])
            endpoint = str(item.get("name", ""))
            endpoint_match = (
                endpoint.lower() in query_lower
                or any(str(tag).lower() in query_lower for tag in best_for)
                or endpoint in type_to_endpoints.get(query_type, set())
            )
            if not endpoint_match:
                continue
            text = "\n".join(
                [
                    f"- endpoint: {endpoint}",
                    f"- route: {item.get('route', '')}",
                    f"- purpose: {item.get('purpose', '')}",
                    f"- best_for: {', '.join(best_for)}",
                ]
            )
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Endpoint: {endpoint}",
                    content=text,
                    priority=3.4 if endpoint in type_to_endpoints.get(query_type, set()) else 3.0,
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "endpoint_match",
                        "endpoint_match": True,
                    },
                )
            )
        return snippets

    def _query_playbook_snippets(self, path: Path, query: str, max_chars: int) -> List[ContextSnippet]:
        text = self._read_text_file(path)
        if not text:
            return []

        query_type = self._infer_query_type(query)
        sections = self._split_markdown_sections(text)
        snippets: List[ContextSnippet] = []
        for title, content in sections:
            normalized_title = title.lower().replace("_", " ")
            matched = bool(query_type) and query_type.lower() in normalized_title
            routing_hint = "preferred_table_family" in content or "preferred_endpoint" in content
            snippets.append(
                ContextSnippet(
                    layer="knowledge",
                    title=f"Playbook: {title}",
                    content=self._compress_text(content, max_chars, query),
                    priority=3.5 if matched else (2.9 if routing_hint else 2.2),
                    source=self._safe_relative(path),
                    metadata={
                        "kind": "routing_rule" if routing_hint else "raw_playbook",
                        "query_type_match": matched,
                    },
                )
            )
        return snippets

    def _split_markdown_sections(self, text: str) -> List[tuple[str, str]]:
        sections: List[tuple[str, str]] = []
        current_title = "Document"
        current_lines: List[str] = []
        for line in str(text or "").splitlines():
            if line.startswith("## ") or line.startswith("### "):
                if current_lines:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line.lstrip("# ").strip()
                current_lines = []
            else:
                current_lines.append(line)
        if current_lines:
            sections.append((current_title, "\n".join(current_lines).strip()))
        return sections

    def _pattern_match_bonus(self, query: str, pattern: str) -> float:
        query_lower = query.lower()
        normalized = pattern.replace("*", "").lower()
        if normalized and normalized in query_lower:
            return 0.9
        if pattern.endswith("Run") and any(
            token in query_lower for token in ["run", "running", "state", "status", "运行", "停机", "启动"]
        ):
            return 0.45
        if pattern.endswith("_T") and any(token in query_lower for token in ["温度", "temperature"]):
            return 0.35
        if pattern.endswith("_P") and any(token in query_lower for token in ["压力", "pressure", "功率", "power"]):
            return 0.3
        if pattern.endswith("_F") and any(token in query_lower for token in ["流量", "flow"]):
            return 0.3
        return 0.0

    def _infer_query_type(self, query: str) -> str:
        q = str(query or "").lower()
        if any(token in q for token in ["是否", "运行", "停机", "状态", "state", "running", "stopped"]):
            return "state query"
        if any(token in q for token in ["比较", "差值", "高于", "低于", "bridge", "chain", "intersection", "窗口", "同时"]):
            return "comparison"
        if any(
            token in q
            for token in ["最大值", "最小值", "平均值", "均值", "标准差", "极差", "max", "min", "mean", "avg", "std", "range"]
        ):
            return "single-variable stat"
        if any(token in q for token in ["异常", "异常片段", "趋势", "abnormal", "anomaly", "trend"]):
            return "trend"
        if any(token in q for token in ["报告", "建议", "成本", "价格", "business", "forecast", "value"]):
            return "business explanation"
        return ""

    def _extract_explicit_variables(self, query: str) -> List[str]:
        candidates = re.findall(r"\b[A-Za-z0-9_]+\b", str(query or ""))
        variables: List[str] = []
        for token in candidates:
            if len(token) < 3:
                continue
            if "_" not in token and not (re.search(r"[A-Za-z]", token) and re.search(r"\d", token)):
                continue
            variables.append(token)
        return list(dict.fromkeys(variables))

    def _latest_user_text(self, messages: List[Any]) -> str:
        for message in reversed(messages):
            if getattr(message, "role", None) == "user":
                content = getattr(message, "content", "")
                if isinstance(content, list):
                    return " ".join(
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    ).strip()
                return str(content or "").strip()
        return ""

    def _safe_relative(self, path: Path) -> str:
        for root in (self.store.session_workspace_dir, self.store.agent_dir, self.store.base_dir):
            try:
                return str(path.relative_to(root)).replace("\\", "/")
            except Exception:
                continue
        return str(path)

    def _shorten(self, text: str, limit: int) -> str:
        value = " ".join(str(text or "").split())
        if len(value) <= limit:
            return value
        return value[:limit].rstrip() + "..."
