# GNACV Predictive Sales Forecast

An interactive Streamlit dashboard for forecasting Gross New Annual Contract Value (GNACV) across reps, segments, and quarters.

## Features

- **6–12 month GNACV forecast** with 90% confidence intervals (Holt-Winters model)
- **Quarter pacing chart** — compare current quarter vs same quarter last year, last quarter, or 4Q rolling average
- **Rep performance** — GNACV vs quota for the last 6 months
- **Segment mix** — Enterprise / Mid-Market / SMB breakdown
- **Seasonality index** — monthly over/underperformance vs annual average
- Sidebar filters by rep, segment, and forecast horizon

## Quickstart

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## Deploying

Push to GitHub and connect to [Streamlit Community Cloud](https://share.streamlit.io) — set the main file to `src/app.py`.

## Using real data

Replace `generate_data()` in `src/app.py` with your own data source. Required columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | date | First day of the month |
| `rep` | str | Sales rep name |
| `segment` | str | Customer segment |
| `gnacv` | float | GNACV closed that month |
| `quota` | float | Rep quota for that month |
| `deals` | int | Number of deals closed |
