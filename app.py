"""
Root app.py — Production Streamlit Dashboard for Sales Forecasting System.

Run locally (after starting the API on port 8000):
    streamlit run app.py

Or use the one-click launcher:
    start_local.bat
"""

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "60"))

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

# ── Custom CSS for a polished look ────────────────────────────────────────────
st.markdown("""
<style>
    .stMetric { background: #1e2130; border-radius: 8px; padding: 12px; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 8px 20px; border-radius: 6px; }
    h1 { color: #4fa3e0; }
    .sidebar .sidebar-content { background: #161b2e; }
</style>
""", unsafe_allow_html=True)


# ── Cached API helpers ─────────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def fetch_health() -> dict:
    return requests.get(f"{API_URL}/health", timeout=HTTP_TIMEOUT).json()


@st.cache_data(ttl=30)
def fetch_states() -> list[str]:
    r = requests.get(f"{API_URL}/states", timeout=HTTP_TIMEOUT)
    if r.ok:
        return r.json().get("states", [])
    return []


@st.cache_data(ttl=30)
def fetch_metrics() -> dict:
    r = requests.get(f"{API_URL}/metrics", timeout=HTTP_TIMEOUT)
    return r.json() if r.ok else {}


def fetch_predict(state: str, horizon: int, conformal: bool) -> dict:
    r = requests.get(
        f"{API_URL}/predict",
        params={"state": state, "horizon": horizon, "conformal": str(conformal).lower()},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def fetch_breakdown(state: str, horizon: int, conformal: bool) -> dict:
    r = requests.get(
        f"{API_URL}/predict/breakdown",
        params={"state": state, "horizon": horizon, "conformal": str(conformal).lower()},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def fetch_backtest(state: str) -> dict:
    r = requests.get(f"{API_URL}/backtest", params={"state": state}, timeout=HTTP_TIMEOUT)
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    return r.json()


def fetch_holiday(state: str) -> dict:
    r = requests.get(f"{API_URL}/holiday_impact", params={"state": state}, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎛️ Controls")
    try:
        health = fetch_health()
        st.success(
            f"✅ API online · registry `{health.get('registry_version') or '—'}` · "
            f"{health.get('states_available', 0)} states ready"
        )
    except Exception as e:  # noqa: BLE001
        st.error(f"❌ API unreachable at **{API_URL}**\n\n`{e}`\n\n"
                 f"Start the API with: `start_local.bat` or run `uvicorn sales_forecast.api.app:app --port 8000`")
        st.stop()

    states = fetch_states()
    if not states:
        st.warning("⚠️ No trained states found.\n\nRun `python train_quick.py` first.")
        st.stop()

    state = st.selectbox("📍 State", states, index=0)
    horizon = st.slider("⏱️ Forecast horizon (weeks)", min_value=1, max_value=24, value=8)
    use_conformal = st.toggle("🎯 Conformal prediction intervals", value=True)
    st.divider()
    st.caption(f"API: `{API_URL}`")
    st.caption(f"Refreshed: {datetime.utcnow().isoformat(timespec='seconds')}Z")
    if st.button("🔄 Refresh all data"):
        st.cache_data.clear()
        st.rerun()

# ── Main header ────────────────────────────────────────────────────────────────

st.markdown("# 📈 Sales Forecasting Dashboard")
st.markdown("*8-week ahead weekly sales forecast per state — powered by ARIMA · SARIMA · Prophet · XGBoost · LSTM*")
st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_forecast, tab_breakdown, tab_backtest, tab_holiday, tab_metrics = st.tabs(
    ["📊 Forecast", "🔍 Model Breakdown", "📉 Walk-forward Backtest", "🎄 Holiday Impact", "📋 Model Metrics"]
)

# ── Tab 1: Forecast ────────────────────────────────────────────────────────────
with tab_forecast:
    st.subheader(f"🗺️ {state} — next {horizon} weeks")
    try:
        pred = fetch_predict(state, horizon, use_conformal)
        df = pd.DataFrame(pred["forecast"])
        df["date"] = pd.to_datetime(df["date"])

        fig = go.Figure()

        if df["yhat_upper"].notna().any() and df["yhat_lower"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df["date"].tolist() + df["date"].tolist()[::-1],
                    y=df["yhat_upper"].tolist() + df["yhat_lower"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(79,163,224,0.15)",
                    line={"width": 0},
                    hoverinfo="skip",
                    name="90% Prediction Interval",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["yhat"],
                mode="lines+markers",
                name="Forecast",
                line={"color": "#4fa3e0", "width": 2.5},
                marker={"size": 7},
            )
        )
        fig.update_layout(
            height=450,
            margin={"l": 10, "r": 10, "t": 30, "b": 30},
            xaxis_title="Week ending",
            yaxis_title="Predicted weekly sales ($)",
            legend={"orientation": "h", "y": 1.05},
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font={"color": "#fafafa"},
        )
        st.plotly_chart(fig, use_container_width=True)

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("CI Method", pred.get("ci_method", "model_native").replace("_", " ").title())
        kpi2.metric("Models Used", " + ".join(m.title() for m in pred["selected_models"]))
        kpi3.metric("Avg Weekly Forecast", f"${df['yhat'].mean():,.0f}")
        kpi4.metric("8-Week Total", f"${df['yhat'].sum():,.0f}")

        with st.expander("📄 Raw forecast table"):
            st.dataframe(df.style.format({"yhat": "${:,.0f}", "yhat_lower": "${:,.0f}", "yhat_upper": "${:,.0f}"}), use_container_width=True)

    except Exception as e:
        st.error(f"Forecast error: {e}")

# ── Tab 2: Member breakdown ────────────────────────────────────────────────────
with tab_breakdown:
    st.subheader("🔍 Per-model forecast comparison")
    try:
        bd = fetch_breakdown(state, horizon, use_conformal)
        weights = bd["ensemble_weights"]
        ens = pd.DataFrame(bd["ensemble"]).assign(model="ensemble")
        members = []
        for name, points in bd["members"].items():
            m = pd.DataFrame(points)
            m["model"] = name
            members.append(m)
        big = pd.concat([ens, *members], ignore_index=True)
        big["date"] = pd.to_datetime(big["date"])

        fig = px.line(
            big, x="date", y="yhat", color="model", markers=True, height=450,
            labels={"yhat": "Sales ($)", "date": "Week"},
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig.update_layout(
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font={"color": "#fafafa"},
            margin={"l": 10, "r": 10, "t": 30, "b": 30},
        )
        st.plotly_chart(fig, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**⚖️ Ensemble weights**")
            w_df = pd.DataFrame({"model": list(weights.keys()), "weight": list(weights.values())})
            fig2 = px.bar(
                w_df, x="model", y="weight", height=280,
                color="model", color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig2.update_layout(
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font={"color": "#fafafa"}, showlegend=False,
                margin={"l": 10, "r": 10, "t": 10, "b": 30},
            )
            st.plotly_chart(fig2, use_container_width=True)
        with col_r:
            st.markdown("**📋 Weight table**")
            st.dataframe(w_df.style.format({"weight": "{:.3f}"}), use_container_width=True)
    except Exception as e:
        st.error(f"Breakdown error: {e}")

# ── Tab 3: Walk-forward backtest ───────────────────────────────────────────────
with tab_backtest:
    st.subheader("📉 Walk-forward CV: realized vs predicted")
    try:
        bt = fetch_backtest(state)
        if not bt:
            st.info("No backtest data yet. Run training first: `python train_quick.py`")
        else:
            rows = pd.DataFrame(bt["rows"])
            rows["date"] = pd.to_datetime(rows["date"])
            long = rows.melt(id_vars=["date"], var_name="series", value_name="value")
            fig = px.line(
                long, x="date", y="value", color="series", markers=False, height=420,
                labels={"value": "Sales ($)", "date": "Date"},
                color_discrete_sequence=["#ffffff", "#4fa3e0", "#f4a261", "#e63946", "#2ec4b6"],
            )
            fig.update_layout(
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font={"color": "#fafafa"},
                margin={"l": 10, "r": 10, "t": 30, "b": 30},
            )
            st.plotly_chart(fig, use_container_width=True)

            agg = bt.get("aggregate_metrics") or {}
            if agg:
                st.markdown("**📊 Aggregate CV metrics (mean across folds)**")
                tbl = pd.DataFrame(agg).T
                st.dataframe(tbl.style.format("{:.2f}"), use_container_width=True)
    except Exception as e:
        st.error(f"Backtest error: {e}")

# ── Tab 4: Holiday impact ──────────────────────────────────────────────────────
with tab_holiday:
    st.subheader("🎄 Historical holiday-week sales lift")
    try:
        h = fetch_holiday(state)
        c1, c2, c3 = st.columns(3)
        c1.metric("Non-holiday avg", f"${h['non_holiday_avg']:,.0f}")
        c2.metric("Holiday avg", f"${h['holiday_avg']:,.0f}")
        c3.metric("Lift %", f"{h['holiday_lift_pct']:+.1f}%",
                  delta=f"{h['holiday_lift_pct']:+.1f}%",
                  delta_color="normal")

        per = h.get("per_holiday") or {}
        if per:
            df_h = (
                pd.DataFrame(per)
                .T.reset_index()
                .rename(columns={"index": "holiday"})
                .sort_values("lift_vs_non_holiday_pct", ascending=False)
            )
            fig = px.bar(
                df_h, x="holiday", y="lift_vs_non_holiday_pct", height=380,
                color="lift_vs_non_holiday_pct",
                color_continuous_scale="RdYlGn",
                labels={"lift_vs_non_holiday_pct": "Lift vs non-holiday (%)"},
            )
            fig.update_layout(
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font={"color": "#fafafa"},
                margin={"l": 10, "r": 10, "t": 30, "b": 80},
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_h.style.format({
                "avg_weekly_sales": "${:,.0f}",
                "lift_vs_non_holiday_pct": "{:+.1f}%",
            }), use_container_width=True)
        else:
            st.info("No holidays detected in this state's history.")
    except Exception as e:
        st.error(f"Holiday impact error: {e}")

# ── Tab 5: Model metrics ───────────────────────────────────────────────────────
with tab_metrics:
    st.subheader("📋 Model registry — per-state performance metrics")
    try:
        m = fetch_metrics()
        if m and m.get("states"):
            recs = []
            for entry in m["states"]:
                for model, vals in entry["aggregate_metrics"].items():
                    recs.append({
                        "state": entry["state"],
                        "model": model,
                        **vals,
                        "weight": entry["ensemble_weights"].get(model),
                    })
            df_m = pd.DataFrame(recs)
            c_l, c_r = st.columns(2)
            with c_l:
                fig = px.box(
                    df_m, x="model", y="rmse", height=380,
                    title="RMSE distribution across all states",
                    color="model",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig.update_layout(
                    plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                    font={"color": "#fafafa"}, showlegend=False,
                    margin={"l": 10, "r": 10, "t": 40, "b": 30},
                )
                st.plotly_chart(fig, use_container_width=True)
            with c_r:
                sel = df_m[df_m["state"] == state]
                if not sel.empty:
                    fig2 = px.bar(
                        sel, x="model", y="rmse",
                        title=f"{state} — RMSE per model",
                        color="model",
                        color_discrete_sequence=px.colors.qualitative.Bold,
                        height=380,
                    )
                    fig2.update_layout(
                        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                        font={"color": "#fafafa"}, showlegend=False,
                        margin={"l": 10, "r": 10, "t": 40, "b": 30},
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            st.markdown("**Full metrics table**")
            st.dataframe(
                df_m.sort_values(["state", "rmse"]).style.format({
                    "rmse": "${:,.0f}", "mae": "${:,.0f}",
                    "mape": "{:.1f}%", "smape": "{:.1f}%",
                    "weight": "{:.3f}",
                }),
                use_container_width=True,
            )
        else:
            st.info("No metrics available yet. Run `python train_quick.py` first.")
    except Exception as e:
        st.error(f"Metrics error: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>Sales Forecasting System · ARIMA · SARIMA · Prophet · XGBoost · LSTM · "
    "FastAPI · Streamlit</small></center>",
    unsafe_allow_html=True,
)
