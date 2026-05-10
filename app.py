import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="GNACV Sales Forecast",
    page_icon="📈",
    layout="wide",
)

# ── Synthetic data generation ─────────────────────────────────────────────────

REPS = ["Alice Chen", "Brian Smith", "Carlos Rivera", "Diana Patel", "Ethan Zhao"]
SEGMENTS = ["Enterprise", "Mid-Market", "SMB"]

@st.cache_data
def generate_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    start = date(2022, 1, 1)
    base_acv = {"Enterprise": 120_000, "Mid-Market": 45_000, "SMB": 12_000}
    growth = {"Enterprise": 0.018, "Mid-Market": 0.022, "SMB": 0.025}
    seasonality = {
        1: 0.70, 2: 0.75, 3: 1.10, 4: 0.85, 5: 0.90, 6: 1.15,
        7: 0.80, 8: 0.85, 9: 1.20, 10: 0.95, 11: 0.90, 12: 1.35,
    }
    quota_multiplier = {"Enterprise": 1.05, "Mid-Market": 1.08, "SMB": 1.10}

    for month_offset in range(36):
        period = start + pd.DateOffset(months=month_offset)
        month = period.month
        for rep in REPS:
            for seg in SEGMENTS:
                trend = (1 + growth[seg]) ** month_offset
                noise = rng.normal(1.0, 0.12)
                n_deals = max(1, int(rng.poisson({"Enterprise": 1.5, "Mid-Market": 3, "SMB": 6}[seg])))
                gnacv = base_acv[seg] * trend * seasonality[month] * noise * n_deals
                quota = base_acv[seg] * trend * seasonality[month] * quota_multiplier[seg] * n_deals
                records.append({
                    "date": period.date(),
                    "rep": rep,
                    "segment": seg,
                    "gnacv": round(gnacv, 2),
                    "quota": round(quota, 2),
                    "deals": n_deals,
                })
    return pd.DataFrame(records)


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby("date")
        .agg(gnacv=("gnacv", "sum"), quota=("quota", "sum"), deals=("deals", "sum"))
        .reset_index()
        .sort_values("date")
    )
    monthly["date"] = pd.to_datetime(monthly["date"])
    return monthly


def get_quarter(dt) -> int:
    return (dt.month - 1) // 3 + 1


def build_pacing_data(monthly: pd.DataFrame, benchmark: str) -> dict:
    m = monthly.copy().sort_values("date")
    m["q"] = m["date"].apply(get_quarter)
    m["y"] = m["date"].dt.year
    m["month_in_q"] = m["date"].apply(lambda d: (d.month - 1) % 3 + 1)

    last = m["date"].max()
    cur_q, cur_y = get_quarter(last), last.year

    current = m[(m["y"] == cur_y) & (m["q"] == cur_q)].sort_values("month_in_q")
    cur_cum = current["gnacv"].cumsum().values
    n = len(cur_cum)

    if benchmark == "Same Quarter Last Year":
        ref = m[(m["y"] == cur_y - 1) & (m["q"] == cur_q)].sort_values("month_in_q")
        ref_cum = ref["gnacv"].cumsum().values if len(ref) else np.zeros(3)
        bench_label = f"Q{cur_q} {cur_y - 1}"

    elif benchmark == "Last Quarter":
        pq = cur_q - 1 if cur_q > 1 else 4
        py = cur_y if cur_q > 1 else cur_y - 1
        ref = m[(m["y"] == py) & (m["q"] == pq)].sort_values("month_in_q")
        ref_cum = ref["gnacv"].cumsum().values if len(ref) else np.zeros(3)
        bench_label = f"Q{pq} {py}"

    else:  # 4Q Rolling Average
        quarters, q, y = [], cur_q, cur_y
        for _ in range(4):
            q = q - 1 if q > 1 else 4
            y = y if q != 4 else y - 1
            qdf = m[(m["y"] == y) & (m["q"] == q)].sort_values("month_in_q")
            if len(qdf) == 3:
                quarters.append(qdf["gnacv"].values)
        ref_cum = np.cumsum(np.mean(quarters, axis=0)) if quarters else np.zeros(3)
        bench_label = "4Q Rolling Avg"

    pacing_pct = (cur_cum[-1] / ref_cum[n - 1] * 100) if n > 0 and ref_cum[n - 1] > 0 else 0
    return {
        "cur_cum": cur_cum,
        "ref_cum_full": ref_cum,
        "ref_cum_to_n": ref_cum[:n],
        "n": n,
        "cur_label": f"Q{cur_q} {cur_y} (Current)",
        "bench_label": bench_label,
        "pacing_pct": pacing_pct,
        "cur_q": cur_q,
        "cur_y": cur_y,
    }


def build_forecast(monthly: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    ts = monthly.set_index("date")["gnacv"].asfreq("MS")
    model = ExponentialSmoothing(ts, trend="add", seasonal="add", seasonal_periods=12)
    fit = model.fit(optimized=True)
    forecast = fit.forecast(horizon)
    resid_std = fit.resid.std()

    z = 1.645  # 90% CI
    future_dates = pd.date_range(ts.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
    forecast_df = pd.DataFrame({
        "date": future_dates,
        "gnacv_forecast": forecast.values,
        "lower": forecast.values - z * resid_std,
        "upper": forecast.values + z * resid_std,
    })
    return forecast_df


# ── App ────────────────────────────────────────────────────────────────────────

df = generate_data()
monthly = aggregate_monthly(df)

st.title("📈 GNACV Predictive Sales Forecast")
st.caption("Gross New Annual Contract Value · Synthetic demo data · Holt-Winters time-series model")

# ── Sidebar filters ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters & Settings")

    selected_reps = st.multiselect("Sales Reps", REPS, default=REPS)
    selected_segs = st.multiselect("Segments", SEGMENTS, default=SEGMENTS)
    horizon = st.slider("Forecast horizon (months)", 3, 12, 6)
    show_ci = st.checkbox("Show confidence interval", value=True)

    st.divider()
    st.subheader("Pacing")
    pacing_benchmark = st.radio(
        "Compare current quarter against:",
        ["Same Quarter Last Year", "4Q Rolling Average", "Last Quarter"],
        index=0,
    )

    st.divider()
    st.caption("Model: Holt-Winters Exponential Smoothing (additive trend + seasonality)")

# ── Filtered data ──────────────────────────────────────────────────────────────
filtered = df[df["rep"].isin(selected_reps) & df["segment"].isin(selected_segs)]
monthly_filtered = aggregate_monthly(filtered)
forecast_df = build_forecast(monthly_filtered, horizon)

# ── KPI row ────────────────────────────────────────────────────────────────────
last_actual = monthly_filtered.iloc[-1]
next_forecast = forecast_df.iloc[0]
total_forecast = forecast_df["gnacv_forecast"].sum()
last_12 = monthly_filtered.tail(12)["gnacv"].sum()
yoy_growth = (total_forecast / last_12 - 1) * 100 if last_12 > 0 else 0
attainment = (last_actual["gnacv"] / last_actual["quota"] * 100) if last_actual["quota"] > 0 else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last Month GNACV", f"${last_actual['gnacv']:,.0f}", f"{attainment:.1f}% of quota")
c2.metric("Next Month Forecast", f"${next_forecast['gnacv_forecast']:,.0f}")
c3.metric(f"{horizon}-Month Forecast Total", f"${total_forecast:,.0f}")
c4.metric("Projected YoY Growth", f"{yoy_growth:+.1f}%")

st.divider()

# ── Main forecast chart ────────────────────────────────────────────────────────
fig = go.Figure()

# Historical
fig.add_trace(go.Scatter(
    x=monthly_filtered["date"], y=monthly_filtered["gnacv"],
    name="Actual GNACV", line=dict(color="#4F8EF7", width=2),
    mode="lines+markers", marker=dict(size=5),
))

# Quota line
fig.add_trace(go.Scatter(
    x=monthly_filtered["date"], y=monthly_filtered["quota"],
    name="Quota", line=dict(color="#A0AEC0", width=1.5, dash="dot"),
))

# Confidence interval
if show_ci:
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
        y=pd.concat([forecast_df["upper"], forecast_df["lower"][::-1]]),
        fill="toself", fillcolor="rgba(255,159,64,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="90% Confidence Interval", showlegend=True,
    ))

# Forecast line
fig.add_trace(go.Scatter(
    x=forecast_df["date"], y=forecast_df["gnacv_forecast"],
    name="Forecast", line=dict(color="#FF9F40", width=2.5, dash="dash"),
    mode="lines+markers", marker=dict(size=6, symbol="diamond"),
))

fig.update_layout(
    title="Monthly GNACV: Actuals vs Forecast",
    xaxis_title="Month", yaxis_title="GNACV ($)",
    yaxis_tickformat="$,.0f",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    template="plotly_white",
    height=420,
)
st.plotly_chart(fig, width="stretch")

# ── Pacing chart ───────────────────────────────────────────────────────────────
st.subheader("Quarter Pacing")
pacing = build_pacing_data(monthly_filtered, pacing_benchmark)

month_labels = [f"Month {i+1}" for i in range(3)]
p_col1, p_col2 = st.columns([3, 1])

with p_col1:
    fig_p = go.Figure()

    # Benchmark (full quarter, dashed)
    fig_p.add_trace(go.Scatter(
        x=month_labels, y=pacing["ref_cum_full"],
        name=pacing["bench_label"],
        line=dict(color="#A0AEC0", width=2, dash="dash"),
        mode="lines+markers", marker=dict(size=7),
    ))

    # Current quarter (solid, up to months available)
    fig_p.add_trace(go.Scatter(
        x=month_labels[: pacing["n"]], y=pacing["cur_cum"],
        name=pacing["cur_label"],
        line=dict(color="#4F8EF7", width=2.5),
        mode="lines+markers", marker=dict(size=8),
    ))

    # Shade gap / surplus between current and benchmark
    n = pacing["n"]
    if n > 0:
        above = pacing["cur_cum"][-1] >= pacing["ref_cum_to_n"][-1]
        fill_color = "rgba(72,187,120,0.15)" if above else "rgba(252,129,129,0.15)"
        fig_p.add_trace(go.Scatter(
            x=month_labels[:n] + month_labels[:n][::-1],
            y=list(pacing["cur_cum"]) + list(pacing["ref_cum_to_n"])[::-1],
            fill="toself", fillcolor=fill_color,
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False, hoverinfo="skip",
        ))

    fig_p.update_layout(
        xaxis_title="Month within Quarter",
        yaxis_title="Cumulative GNACV ($)",
        yaxis_tickformat="$,.0f",
        template="plotly_white",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        margin=dict(t=30, b=10),
    )
    st.plotly_chart(fig_p, width="stretch")

with p_col2:
    pct = pacing["pacing_pct"]
    color = "#48BB78" if pct >= 100 else "#FC8181"
    delta_label = f"{pct - 100:+.1f}pp vs benchmark"
    st.metric(
        label=f"Pacing vs {pacing['bench_label']}",
        value=f"{pct:.1f}%",
        delta=delta_label,
        delta_color="normal",
    )
    st.caption(
        f"**{pacing['cur_label']}** — cumulative GNACV through Month {pacing['n']} "
        f"is {'ahead of' if pct >= 100 else 'behind'} **{pacing['bench_label']}** "
        f"by **{abs(pct - 100):.1f}pp**."
    )

st.divider()

# ── Second row: rep breakdown + segment mix ────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Rep Performance (Last 6 Months)")
    cutoff = monthly_filtered["date"].max() - pd.DateOffset(months=6)
    rep_perf = (
        filtered[filtered["date"] >= cutoff.date()]
        .groupby("rep")
        .agg(gnacv=("gnacv", "sum"), quota=("quota", "sum"))
        .assign(attainment=lambda d: d["gnacv"] / d["quota"] * 100)
        .sort_values("gnacv", ascending=True)
        .reset_index()
    )
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        y=rep_perf["rep"], x=rep_perf["gnacv"],
        name="GNACV", orientation="h", marker_color="#4F8EF7",
    ))
    fig2.add_trace(go.Bar(
        y=rep_perf["rep"], x=rep_perf["quota"],
        name="Quota", orientation="h", marker_color="#E2E8F0",
    ))
    fig2.update_layout(
        barmode="overlay", xaxis_tickformat="$,.0f",
        template="plotly_white", height=300,
        legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig2, width="stretch")

with col_right:
    st.subheader("GNACV by Segment (Last 12 Months)")
    cutoff12 = monthly_filtered["date"].max() - pd.DateOffset(months=12)
    seg_mix = (
        filtered[filtered["date"] >= cutoff12.date()]
        .groupby("segment")["gnacv"]
        .sum()
        .reset_index()
    )
    fig3 = px.pie(
        seg_mix, values="gnacv", names="segment",
        color_discrete_sequence=["#4F8EF7", "#FF9F40", "#63B3ED"],
        hole=0.45,
    )
    fig3.update_layout(template="plotly_white", height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig3, width="stretch")

# ── Forecast table ─────────────────────────────────────────────────────────────
st.subheader("Forecast Detail")
display_forecast = forecast_df.copy()
display_forecast["date"] = display_forecast["date"].dt.strftime("%b %Y")
display_forecast.columns = ["Month", "Forecast ($)", "Lower Bound ($)", "Upper Bound ($)"]
for col in ["Forecast ($)", "Lower Bound ($)", "Upper Bound ($)"]:
    display_forecast[col] = display_forecast[col].apply(lambda v: f"${v:,.0f}")
st.dataframe(display_forecast, width="stretch", hide_index=True)

# ── Seasonality insight ────────────────────────────────────────────────────────
st.subheader("Monthly Seasonality Pattern")
monthly_filtered["month_name"] = monthly_filtered["date"].dt.strftime("%b")
monthly_filtered["month_num"] = monthly_filtered["date"].dt.month
seasonal = (
    monthly_filtered.groupby(["month_num", "month_name"])["gnacv"]
    .mean()
    .reset_index()
    .sort_values("month_num")
)
avg = seasonal["gnacv"].mean()
seasonal["index"] = seasonal["gnacv"] / avg * 100

fig4 = go.Figure(go.Bar(
    x=seasonal["month_name"], y=seasonal["index"],
    marker_color=["#4F8EF7" if v >= 100 else "#FC8181" for v in seasonal["index"]],
    text=seasonal["index"].apply(lambda v: f"{v:.0f}"),
    textposition="outside",
))
fig4.add_hline(y=100, line_dash="dot", line_color="#A0AEC0")
fig4.update_layout(
    yaxis_title="Seasonality Index (100 = avg)",
    template="plotly_white", height=280,
    margin=dict(t=10, b=10),
)
st.plotly_chart(fig4, width="stretch")
