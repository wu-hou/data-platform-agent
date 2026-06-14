# Query Playbook

## Data Domains

The homework 2 platform exposes several stable data domains:

- Telemetry / measurements
- State / run status
- Forecast and forecast-derived cost
- Anomaly detection
- Prices
- Reports and advice
- System and streaming status

## Variable Naming Heuristics

Common benchmark variables reveal several recurring patterns:

- `*JZ_Run`
  - Unit run-state indicator.
  - Usually binary: `1` means running, `0` means stopped.
  - Useful for state queries, segmentation, startup/shutdown event detection,
    and bridge problems.
- `*LDSCS_T`
  - Cooling-water related temperature series.
  - Common in statistics, anomaly, stability, and transformation questions.
- `*LDSHS_T`
  - Another cooling-water / return-water style temperature series.
  - Often paired with `LDSCS_T` for comparison and stability analysis.
- `*FDJ_RUN`
  - Fan / auxiliary device run-state variable.
- `*_T`
  - Temperature measurement.
- `*_P`
  - Pressure or power-like measurement, exact meaning requires runtime check.
- `*_F`
  - Flow measurement.
- `*_TOTAL`
  - Cumulative or totalized value.

## Query Strategy By Question Type

### Single-variable stat

- preferred_table_family: point_telemetry_history
- preferred_endpoint: point_hourly
- Parse variable and time window.
- Route to telemetry history.
- Compute metric such as `max`, `min`, `mean`, `std`, or `range`.

### State query

- preferred_table_family: run_state_history
- preferred_endpoint: latest or point_hourly
- Parse state variable, time point or interval.
- Route to state history.
- Convert `1/0` into running/stopped semantics.

### Comparison / bridge

- preferred_table_family: run_state_history + point_telemetry_history
- preferred_endpoint: point_hourly
- Usually needs 2-step reasoning:
  - find an event or anchor time from a state variable
  - build time windows around that anchor
  - query target variables inside those windows

### Trend / anomaly

- preferred_table_family: anomaly_results or point_telemetry_history
- preferred_endpoint: anomalies or point_hourly
- Prefer anomaly or forecast endpoints when they already expose the needed
  result.
- Otherwise query telemetry and compute trend or threshold-based logic.

### Business explanation

- preferred_table_family: daily_reports_and_advice or energy_prices or forecast_outputs
- Prefer reports, advice, energy-value, prices, and forecast-cost surfaces.

## Endpoint Selection Rules

- `latest`
  - nearest point queries, current value questions
- `point_hourly`
  - point-level time-window stats
- `station_hourly`
  - station aggregate or multi-point summaries
- `forecast`
  - future value predictions
- `forecast_cost`
  - forecast linked with cost
- `anomalies`
  - anomaly events or abnormal segment questions
- `prices`
  - energy / supply / price trend questions
- `daily_report`
  - report-style narrative or daily summaries
- `advice`
  - optimization or recommendation context
- `energy_value`
  - energy-value or economic explanation context

## Prompt-Time Use

When this file is recalled into context, the agent should use it to:

- map benchmark-style variables to telemetry/state semantics
- choose a table family before tool execution
- avoid treating state, telemetry, forecast, price, and anomaly data as the
  same source
