# Sales Forecasting System 📈

A production-grade, end-to-end time series forecasting pipeline for retail sales. The system performs automated model selection across 5 major model families, generates ensembles, provides explainable AI via SHAP, and offers a feature-rich dashboard for business intelligence.

## 🚀 Key Features

### 1. Multi-Model Benchmarking
Trains and evaluates five distinct model families per state:
- **Statistical**: ARIMA, SARIMA (via Statsmodels)
- **Probabilistic**: Prophet (via Meta)
- **Machine Learning**: XGBoost (tuned with Optuna hyperparameter optimization)
- **Deep Learning**: Multi-step LSTM (via PyTorch)

### 2. Walk-Forward Cross-Validation
Uses a leakage-safe walk-forward strategy (expanding window training) to benchmark models. This ensures that validation metrics reflect real-world performance.

### 3. Automated Model Ensembling
- **Dynamic Selection**: Ranks models by RMSE and selects the Top-K (configurable) performers.
- **Weighting Schemes**: Supports Inverse-RMSE, Softmax, and Ridge Stacking (simplex-projected weights).

### 4. Interactive Dashboard (Streamlit)
- **Forecast Explorer**: Visualize 8-week predictions with 90% conformal confidence intervals.
- **Model Leaderboard**: New global view comparing RMSE across all 43 states with "Winning Model" highlighting.
- **Model Scorecard**: Detailed per-state breakdown of MAE, RMSE, and MAPE for every benchmarked model.
- **Holiday Impact**: Statistical analysis of sales lift across US holidays.
- **Backtest Replay**: Replays historical walk-forward predictions vs. realized truth.

### 5. Production Ready
- **FastAPI Backend**: Asynchronous training jobs, prediction endpoints, and PDF report generation.
- **Versioned Model Registry**: Every training run is versioned and reproducible.
- **Drift Detection**: Integrated PSI and KS-test monitoring for data distribution shifts.
- **Prometheus Metrics**: Ready for operational monitoring.

## 📁 Project Structure

```text
├── config.yaml              # Single source of truth for all parameters
├── pyproject.toml           # Modern Python dependency management
├── src/sales_forecast/
│   ├── api/                 # FastAPI application and schemas
│   ├── data/                # Data loaders and preprocessors
│   ├── features/            # Advanced feature engineering
│   ├── models/              # Model implementations (BaseModel interface)
│   ├── training/            # End-to-end training pipeline logic
│   └── utils/               # Drift detection, versioning, and logging
├── dashboard/               # Streamlit interactive application
├── data/raw/                # Source data (sales_data.csv)
├── tests/                   # Comprehensive Pytest suite
└── docker-compose.yml       # One-command full-stack deployment
```

## 🛠️ Getting Started

### Local Installation
1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -e .
   ```

### Training
To train the system on all states:
```bash
python train_quick.py
```
*Note: Use `--demo` flag for a fast run on top states with minimal tuning.*

### Running the Services
Start the API and Dashboard in two separate terminals:

**Terminal 1 (API):**
```bash
uvicorn sales_forecast.api.app:app --host 0.0.0.0 --port 8000
```

**Terminal 2 (Dashboard):**
```bash
API_URL=http://localhost:8000 streamlit run dashboard/streamlit_app.py
```

### Docker Deployment
```bash
docker compose up --build
```

## 📊 Evaluation Metrics
The system benchmarks models using:
- **RMSE**: Root Mean Squared Error (primary for ensembling)
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error (business-friendly accuracy)

---
*Developed for Nikkclaws/sales-forecasting-system-main*
