#!/bin/bash
# Start FastAPI backend in the background on internal port 8000
uvicorn sales_forecast.api.app:app --host 0.0.0.0 --port 8000 &

# Start Streamlit dashboard in the foreground on Hugging Face required port 7860
API_URL=http://localhost:8000 streamlit run dashboard/streamlit_app.py --server.address=0.0.0.0 --server.port=7860
