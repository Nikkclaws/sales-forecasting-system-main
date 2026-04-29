from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

app = FastAPI(title="Sales Forecast API")

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sample data (in real app, this would come from your trained models)
STATES = ["California", "Texas", "New York", "Florida", "Illinois", "Pennsylvania", "Ohio", "Georgia"]

class ForecastResponse(BaseModel):
    state: str
    horizon_weeks: int
    forecast: List[dict]

@app.get("/")
def read_root():
    return {"message": "Sales Forecast API", "version": "1.0.0"}

@app.get("/health")
def health_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

@app.get("/states")
def get_states():
    return {"states": STATES}

@app.get("/predict")
def get_forecast(state: str, horizon: int = 8, conformal: bool = False):
    if state not in STATES:
        raise HTTPException(status_code=404, detail=f"State {state} not found")
    
    # Generate sample forecast (replace with real model predictions)
    forecast = []
    base_value = np.random.uniform(100000, 500000)  # Random base sales
    
    for i in range(horizon):
        future_date = datetime.now() + timedelta(weeks=i+1)
        # Add some trend and seasonality
        trend = base_value * (1 + 0.02 * i)  # 2% growth trend
        seasonal = trend * (1 + 0.1 * np.sin(2 * np.pi * i / 52))  # Yearly seasonality
        noise = seasonal * np.random.normal(0, 0.05)  # 5% noise
        
        value = seasonal + noise
        
        forecast_item = {
            "date": future_date.strftime("%Y-%m-%d"),
            "yhat": round(value, 2)
        }
        
        if conformal:
            # Add confidence intervals
            lower = value * 0.9  # 10% lower bound
            upper = value * 1.1  # 10% upper bound
            forecast_item["yhat_lower"] = round(lower, 2)
            forecast_item["yhat_upper"] = round(upper, 2)
        
        forecast.append(forecast_item)
    
    return {
        "state": state,
        "horizon_weeks": horizon,
        "selected_models": ["xgboost", "prophet"],
        "ensemble_weights": {"xgboost": 0.6, "prophet": 0.4},
        "forecast": forecast
    }

@app.get("/metrics")
def get_metrics():
    # Return sample model metrics
    metrics = []
    for state in STATES:
        metrics.append({
            "state": state,
            "selected_models": ["xgboost", "prophet"],
            "ensemble_weights": {"xgboost": 0.6, "prophet": 0.4},
            "aggregate_metrics": {
                "xgboost": {"rmse": np.random.uniform(15000000, 25000000)},
                "prophet": {"rmse": np.random.uniform(18000000, 28000000)}
            }
        })
    
    return {"states": metrics}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
