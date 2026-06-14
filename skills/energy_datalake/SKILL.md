# Energy Data Lake Skill

This skill provides the agent with stable domain context for the homework 2
energy data lake. It is intentionally light on execution and heavy on
grounding: table families, variable naming, endpoint routing, and field-level
heuristics live here so the agent can choose the right query path before it
starts reasoning.

## What This Skill Knows

- The data lake is centered on plant/station telemetry, forecast outputs,
  anomaly results, prices, reports, and system status.
- The agent should prefer real homework 2 APIs and data-lake tools over free
  text speculation.
- Variable names in the homework 3 test set follow recurring patterns that can
  be mapped to table families and analysis intents.

## Files To Read First

1. `docs/query_playbook.md`
2. `metadata/table_catalog.json`
3. `metadata/variable_catalog.json`
4. `metadata/endpoint_catalog.json`

## How To Use This Skill

1. When the user asks a data question, first identify:
   - target variable(s)
   - time range
   - analysis type: query / stat / comparison / trend / anomaly / explanation
2. Use `metadata/variable_catalog.json` to understand variable naming and
   likely semantic families.
3. Use `metadata/table_catalog.json` and `metadata/endpoint_catalog.json` to
   choose the most relevant table family or API endpoint.
4. When exact table names or field names are uncertain, verify with the real
   homework 2 platform instead of guessing.
5. For runtime execution, prefer these tools:
   - `get_homework2_platform_overview`
   - `query_homework2_platform_api`

## Routing Hints

- Real-time or latest point value questions:
  - prefer `latest`
- Time-windowed single-point or multi-point telemetry statistics:
  - prefer `point_hourly` or station telemetry tables
- Station-level aggregate questions:
  - prefer `station_hourly`
- Forecast, cost, supply, or evaluation:
  - prefer `forecast`, `forecast_cost`, `forecast_evaluation`, `supply_forecast`
- Price questions:
  - prefer `prices`
- Anomaly questions:
  - prefer `anomalies`
- Business interpretation / report questions:
  - prefer `daily_report`, `advice`, `energy_value`
- Platform health or system state:
  - prefer `summary`, `system_status`, `streaming_status`, `health`

## Important Constraint

The exact physical schema of each group's homework 2 deployment may differ.
This skill therefore separates:

- stable semantic metadata inferred from the homework 3 benchmark and platform
  API surface
- exact runtime verification, which must come from the real homework 2 tools

Do not invent fields or claim exact table names unless they are verified at
runtime.
