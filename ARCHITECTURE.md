# Architecture

## Overview

Single-page Streamlit app (`src/app.py`). No backend service, no database — all computation runs in the browser session.

```
src/app.py
│
├── generate_data()          synthetic data: 5 reps × 3 segments × 36 months
├── aggregate_monthly()      roll up to monthly totals (gnacv, quota, deals)
├── build_forecast()         Holt-Winters forecast → DataFrame with CI bands
├── get_quarter()            helper: date → quarter number (1–4)
└── build_pacing_data()      compute cumulative QTD vs chosen benchmark
```

## Data flow

```
generate_data()
    │  (rep × segment × month rows)
    ▼
sidebar filters (rep, segment)
    │
aggregate_monthly()
    │  (one row per month)
    ├──▶ build_forecast()   → forecast chart + table
    └──▶ build_pacing_data() → pacing chart + KPI
```

## Forecasting model

**Holt-Winters Exponential Smoothing** (additive trend + additive seasonality, period = 12 months).

- Chosen because GNACV has both a growth trend and strong monthly seasonality (Q4 spike, slow Jan/Feb).
- Confidence interval: `forecast ± 1.645 × residual_std` (90% CI).
- Fitted fresh on each filter change (fast enough at 36 data points).

## Pacing benchmarks

| Option | Logic |
|--------|-------|
| Same Quarter Last Year | Same Q, prior year |
| Last Quarter | Q-1 (wraps year boundary) |
| 4Q Rolling Average | Mean of last 4 complete quarters |

Pacing % = `current_cumulative_GNACV / benchmark_cumulative_at_same_month × 100`

## Scaling to real data

To connect a real data source, replace `generate_data()` with a function that returns a DataFrame with the same schema. For large datasets, wrap it with `@st.cache_data(ttl=3600)` to avoid re-querying on every interaction.
