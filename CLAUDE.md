# GNACV Forecast — Claude Notes

## Project
Streamlit dashboard for predictive GNACV (Gross New Annual Contract Value) sales forecasting.

## Run the app
```bash
streamlit run src/app.py
```

## Key files
- `src/app.py` — single-file Streamlit app (data generation, forecasting, all charts)
- `requirements.txt` — pip dependencies

## Architecture
- Synthetic data generated in `generate_data()` — 36 months, 5 reps, 3 segments
- Forecasting via Holt-Winters Exponential Smoothing (`statsmodels`)
- Pacing logic in `build_pacing_data()` — supports 3 benchmark modes
- All charts use Plotly

## Conventions
- No external database — data is generated in-memory and cached with `@st.cache_data`
- Adding real data: replace `generate_data()` with a CSV/DB read; keep the same output schema (`date`, `rep`, `segment`, `gnacv`, `quota`, `deals`)
