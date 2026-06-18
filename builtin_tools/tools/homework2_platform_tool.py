"""
Homework2 platform integration tool.

Exposes a small, stable surface for homework3 so the agent can reference
the existing distributed data platform built in homework2.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

from builtin_tools.base_tool import BaseBuiltinTool
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Homework2PlatformTool(BaseBuiltinTool):
    """Read homework2 platform metadata and query selected API endpoints."""

    ENDPOINT_MAP = {
        "health": "/api/health",
        "summary": "/api/summary",
        "latest": "/api/latest",
        "point_hourly": "/api/point-hourly",
        "station_hourly": "/api/station-hourly",
        "daily_report": "/api/daily-report",
        "forecast": "/api/forecast",
        "forecast_cost": "/api/forecast-cost",
        "advice": "/api/advice",
        "anomalies": "/api/anomalies",
        "forecast_evaluation": "/api/forecast-evaluation",
        "supply_forecast": "/api/supply-forecast",
        "energy_value": "/api/energy-value",
        "prices": "/api/prices",
        "system_status": "/api/system-status",
        "streaming_status": "/api/streaming-status",
        "fault_tolerance": "/api/validation/fault-tolerance",
    }

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        endpoint_names = sorted(self.ENDPOINT_MAP.keys())
        return [
            {
                "function_name": "get_homework2_platform_overview",
                "display_name": "作业2平台概览",
                "description": (
                    "获取作业2分布式数据智能平台的固定背景信息，包括项目目录、数据目录、"
                    "平台地址和当前可用 API 列表。适合在回答前先建立数据来源上下文。"
                ),
                "parameters_schema": {
                    "type": "object",
                    "properties": {}
                },
            },
            {
                "function_name": "query_homework2_platform_api",
                "display_name": "查询作业2平台API",
                "description": (
                    "查询作业2平台对外 API。适合获取 summary、latest、forecast、anomalies、"
                    "prices、system_status 等结构化结果。"
                ),
                "parameters_schema": {
                    "type": "object",
                    "properties": {
                        "endpoint": {
                            "type": "string",
                            "enum": endpoint_names,
                            "description": "要调用的固定 API 名称",
                        },
                        "params": {
                            "type": "object",
                            "description": "可选查询参数，将按 URL query string 传递",
                            "additionalProperties": True,
                        },
                    },
                    "required": ["endpoint"],
                },
            },
        ]

    def execute(self, function_name: str, arguments: Dict[str, Any]) -> Any:
        if function_name == "get_homework2_platform_overview":
            return self.get_platform_overview()
        if function_name == "query_homework2_platform_api":
            return self.query_platform_api(arguments)
        raise NotImplementedError(f"Homework2PlatformTool 不支持 {function_name}")

    def get_platform_overview(self) -> Dict[str, Any]:
        return {
            "success": True,
            "platform_name": "homework2-data-platform",
            "base_url": settings.homework2_platform_base_url,
            "project_dir": settings.homework2_project_dir,
            "data_dir": settings.homework2_data_dir,
            "dataset_summary": settings.homework2_dataset_summary,
            "available_endpoints": sorted(self.ENDPOINT_MAP.keys()),
        }

    @staticmethod
    def _parse_timestamp(value: Any) -> Optional[datetime]:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        normalized = text.replace("Z", "+00:00").replace(" ", "T")
        try:
            return datetime.fromisoformat(normalized)
        except ValueError:
            return None

    def _filter_point_hourly_rows(self, rows: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
        point_id = params.get("point_id") or params.get("point_name") or params.get("variable")
        start_time = self._parse_timestamp(params.get("start_time"))
        end_time = self._parse_timestamp(params.get("end_time"))

        filtered = rows
        if point_id:
            filtered = [row for row in filtered if row.get("point_id") == point_id]

        if start_time or end_time:
            next_rows: List[Dict[str, Any]] = []
            for row in filtered:
                row_time = self._parse_timestamp(row.get("hour_bucket"))
                if row_time is None:
                    continue
                if start_time and row_time < start_time:
                    continue
                if end_time and row_time > end_time:
                    continue
                next_rows.append(row)
            filtered = next_rows

        filtered.sort(key=lambda row: str(row.get("hour_bucket") or ""))
        return filtered

    def _apply_client_side_safeguards(
        self,
        endpoint: str,
        params: Dict[str, Any],
        payload: Any,
    ) -> Dict[str, Any]:
        if endpoint != "point_hourly" or not isinstance(payload, dict):
            return {
                "payload": payload,
                "meta": {},
            }

        rows = payload.get("data")
        if not isinstance(rows, list):
            return {
                "payload": payload,
                "meta": {},
            }

        filtered_rows = self._filter_point_hourly_rows(rows, params)
        next_payload = dict(payload)
        next_payload["data"] = filtered_rows
        return {
            "payload": next_payload,
            "meta": {
                "client_side_filtered": True,
                "client_side_row_count": len(filtered_rows),
                "client_side_filters": {
                    "point_id": params.get("point_id") or params.get("point_name") or params.get("variable"),
                    "start_time": params.get("start_time"),
                    "end_time": params.get("end_time"),
                },
            },
        }

    @staticmethod
    def _normalize_point_params(endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if endpoint != "point_hourly":
            return params
        normalized = dict(params)
        if not normalized.get("point_id"):
            for alias in ("point_name", "variable", "point"):
                if normalized.get(alias):
                    normalized["point_id"] = normalized[alias]
                    break
        return normalized

    def query_platform_api(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        endpoint = str(arguments.get("endpoint", "")).strip()
        params = self._normalize_point_params(endpoint, arguments.get("params") or {})
        if endpoint not in self.ENDPOINT_MAP:
            return {
                "success": False,
                "error": f"未知 endpoint: {endpoint}",
                "available_endpoints": sorted(self.ENDPOINT_MAP.keys()),
            }

        path = self.ENDPOINT_MAP[endpoint]
        base_url = settings.homework2_platform_base_url.rstrip("/")
        url = f"{base_url}{path}"

        try:
            response = httpx.get(url, params=params, timeout=30.0)
            response.raise_for_status()
            payload = response.json()
            safeguard = self._apply_client_side_safeguards(endpoint, params, payload)
            logger.info(f"Homework2PlatformTool: queried {endpoint} -> {url}")
            return {
                "success": True,
                "endpoint": endpoint,
                "url": str(response.url),
                "status_code": response.status_code,
                "data": safeguard["payload"],
                "meta": safeguard["meta"],
            }
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            logger.error(f"Homework2PlatformTool: HTTP {exc.response.status_code} for {url}: {detail}")
            return {
                "success": False,
                "endpoint": endpoint,
                "url": url,
                "status_code": exc.response.status_code,
                "error": f"HTTP {exc.response.status_code}",
                "detail": detail,
            }
        except httpx.TimeoutException:
            logger.error(f"Homework2PlatformTool: timeout querying {url}")
            return {
                "success": False,
                "endpoint": endpoint,
                "url": url,
                "error": "请求超时",
            }
        except Exception as exc:
            logger.error(f"Homework2PlatformTool: failed querying {url}: {exc}")
            return {
                "success": False,
                "endpoint": endpoint,
                "url": url,
                "error": str(exc),
            }
