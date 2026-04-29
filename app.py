import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime, timedelta
import json

# Configure page
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="chart_with_upwards_trend",
    layout="wide"
)

# API URL (uses local port 7860 for Hugging Face Spaces)
API_URL = "http://localhost:7860"

st.title("Sales Forecasting Dashboard")
st.markdown("Predict future sales with confidence intervals")

# Sidebar for controls
st.sidebar.header("Controls")

# State selection
try:
    # Get available states
    response = requests.get(f"{API_URL}/states", timeout=10)
    if response.status_code == 200:
        states = response.json().get("states", [])
        selected_state = st.sidebar.selectbox("Select State", states)
    else:
        st.error("Could not connect to API. Please check if the API is running.")
        st.stop()
except:
    st.error("API not available. Please start the API service first.")
    st.stop()

# Forecast controls
horizon = st.sidebar.slider("Forecast Horizon (weeks)", 1, 12, 8)
show_confidence = st.sidebar.checkbox("Show Confidence Intervals", True)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"Sales Forecast for {selected_state}")
    
    # Get forecast
    try:
        params = {"state": selected_state, "horizon": horizon}
        if show_confidence:
            params["conformal"] = "true"
            
        response = requests.get(f"{API_URL}/predict", params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            # Create forecast data
            forecast_data = []
            for item in data["forecast"]:
                forecast_data.append({
                    "date": item["date"],
                    "forecast": item["yhat"],
                    "lower": item.get("yhat_lower"),
                    "upper": item.get("yhat_upper")
                })
            
            df = pd.DataFrame(forecast_data)
            df["date"] = pd.to_datetime(df["date"])
            
            # Create plot
            fig = px.line(
                df, 
                x="date", 
                y="forecast",
                title=f"{horizon}-Week Sales Forecast",
                labels={"forecast": "Sales Amount", "date": "Date"}
            )
            
            # Add confidence intervals if available
            if show_confidence and "lower" in df.columns:
                fig.add_scatter(
                    x=df["date"], 
                    y=df["upper"], 
                    mode="lines", 
                    line=dict(width=0),
                    showlegend=False
                )
                fig.add_scatter(
                    x=df["date"], 
                    y=df["lower"], 
                    mode="lines", 
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(0,100,80,0.2)",
                    name="Confidence Interval",
                    showlegend=True
                )
            
            fig.update_layout(showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.error(f"Error getting forecast: {response.status_code}")
            
    except Exception as e:
        st.error(f"Error: {str(e)}")

with col2:
    st.subheader("Model Information")
    
    # Get model info
    try:
        response = requests.get(f"{API_URL}/metrics", timeout=10)
        if response.status_code == 200:
            metrics = response.json()
            
            # Find selected state info
            state_info = None
            for state_data in metrics.get("states", []):
                if state_data["state"] == selected_state:
                    state_info = state_data
                    break
            
            if state_info:
                st.write("**Selected Models:**")
                for model in state_info["selected_models"]:
                    st.write(f"  - {model.title()}")
                
                st.write("**Ensemble Weights:**")
                for model, weight in state_info["ensemble_weights"].items():
                    st.write(f"  - {model.title()}: {weight:.3f}")
                
                st.write("**Performance Metrics:**")
                agg_metrics = state_info["aggregate_metrics"]
                for model, metrics in agg_metrics.items():
                    if model in state_info["selected_models"]:
                        st.write(f"  - {model.title()} RMSE: ${metrics['rmse']:,.0f}")
                        
    except:
        st.write("Model information not available")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit and FastAPI | Powered by Machine Learning")
