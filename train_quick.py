"""
Quick training script for local demo.

Usage:
    python train_quick.py                     # train ALL states
    python train_quick.py California Texas    # train specific states only
    python train_quick.py --demo              # fast demo (top 3 states, minimal tuning)
"""

from __future__ import annotations

import sys
import time

# ── Parse CLI args ─────────────────────────────────────────────────────────────
demo_mode = "--demo" in sys.argv
explicit_states = [a for a in sys.argv[1:] if not a.startswith("--")]

# ── Load config ────────────────────────────────────────────────────────────────
from sales_forecast.config import load_config

cfg = load_config()

# Demo mode: crank down all expensive hyperparameters
if demo_mode:
    print("\nDEMO MODE - using minimal hyperparameters for fast training\n")
    cfg.models.enabled = ["arima", "prophet", "xgboost", "lstm"]  # skip slow sarima
    cfg.models.xgboost.optuna_trials = 3
    cfg.models.xgboost.optuna_timeout_seconds = 30
    cfg.models.lstm.epochs = 15
    cfg.models.lstm.patience = 5
    cfg.cv.max_folds = 2
    cfg.cv.min_validation_folds = 1

# ── Import and run pipeline ────────────────────────────────────────────────────
from sales_forecast.training import TrainingPipeline

states = explicit_states if explicit_states else None

if states:
    print(f"Training states: {states}")
elif demo_mode:
    # Load just the top-3 states by data volume for a quick demo
    from sales_forecast.data import DataLoader, Preprocessor
    df = DataLoader(cfg).load()
    per_state = Preprocessor(cfg).transform(df)
    states = sorted(per_state.keys())[:3]
    print(f"Demo mode - training top 3 states: {states}")
else:
    print("Training ALL states (this may take 30-90 minutes)")

print("=" * 60)
t0 = time.time()

pipe = TrainingPipeline(cfg)
report = pipe.run(states=states)

elapsed = time.time() - t0
print("=" * 60)
print(f"Training complete in {elapsed / 60:.1f} minutes")
print(f"   Registry version : {report.version}")
print(f"   States trained   : {len(report.states)}")

ok, failed = [], []
for s, r in report.states.items():
    if r.error:
        failed.append(f"  FAILED {s}: {r.error}")
    else:
        ok.append(f"  OK {s} -> {r.selected_models} (weights: {r.ensemble_weights})")

print("\nResults:")
for line in ok:
    print(line)
if failed:
    print("\nFailed states:")
    for line in failed:
        print(line)

print("\n" + "=" * 60)
print("Next steps:")
print("   1. Open a NEW terminal and run:  start_local.bat")
print("   OR manually:")
print("   Terminal 1 → uvicorn sales_forecast.api.app:app --host 0.0.0.0 --port 8000")
print("   Terminal 2 → streamlit run app.py --server.port 8501")
print("   Dashboard  → http://localhost:8501")
print("   API docs   → http://localhost:8000/docs")
