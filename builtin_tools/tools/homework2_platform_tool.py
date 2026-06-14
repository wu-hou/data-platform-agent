"""
Homework2 platform integration tool.

Exposes a small, stable surface for homework3 so the agent can reference
the existing distributed data platform built in homework2.
"""
from typing import Any, Dict, List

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

    def query_platform_api(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        endpoint = str(arguments.get("endpoint", "")).strip()
        params = arguments.get("params") or {}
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
            logger.info(f"Homework2PlatformTool: queried {endpoint} -> {url}")
            return {
                "success": True,
                "endpoint": endpoint,
                "url": str(response.url),
                "status_code": response.status_code,
                "data": payload,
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
