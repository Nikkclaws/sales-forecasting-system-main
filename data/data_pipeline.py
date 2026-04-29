"""
data/data_pipeline.py
────────────────────────────────────────────────────────────
Production data ingestion + cleaning pipeline.

Responsibilities:
  1. Load raw CSV with mixed date formats
  2. Parse & clean the 'Total' column (remove commas, spaces)
  3. Validate schema
  4. Aggregate by State + Date (sum over categories)
  5. Resample to weekly frequency per state
  6. Detect and treat outliers
  7. Persist processed data to parquet
"""

import os
import re
import shutil
import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from utils.config_loader import get_config, get_section
from utils.helpers import (
    parse_mixed_dates,
    resample_state_series,
    treat_outliers,
    validate_series,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class DataPipeline:
    """End-to-end data loading, cleaning, and preparation."""

    def __init__(self, raw_path: Optional[str] = None):
        cfg = get_section("data")
        self.raw_path = Path(raw_path or cfg["raw_path"])
        self.processed_path = Path(cfg["processed_path"])
        self.date_col = cfg["date_column"]
        self.target_col = cfg["target_column"]
        self.state_col = cfg["state_column"]
        self.category_col = cfg["category_column"]
        self.freq = cfg["resample_freq"]
        self.interp = cfg["interpolation_method"]
        self.outlier_method = cfg["outlier_method"]
        self.iqr_mult = cfg["iqr_multiplier"]
        self.z_thresh = cfg["outlier_threshold"]

        self.processed_path.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load ──────────────────────────────────────────────

    def load_raw(self) -> pd.DataFrame:
        """Load raw CSV and return a clean base DataFrame."""
        logger.info(f"Loading raw data from: {self.raw_path}")

        df = pd.read_csv(self.raw_path, encoding="utf-8-sig")
        logger.info(f"  Raw shape: {df.shape}")

        # ── Schema validation ────────────────────────────────────
        required = [self.state_col, self.date_col, self.target_col]
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}. Found: {df.columns.tolist()}")

        # ── Parse numeric target ─────────────────────────────────
        df[self.target_col] = (
            df[self.target_col]
            .astype(str)
            .str.replace(r"[\s,]", "", regex=True)   # remove spaces and commas
            .str.strip()
            .replace("", np.nan)
            .astype(float)
        )

        # ── Parse dates (mixed format) ───────────────────────────
        df[self.date_col] = parse_mixed_dates(df[self.date_col])
        unparsed = df[self.date_col].isna().sum()
        if unparsed > 0:
            warnings.warn(f"{unparsed} dates could not be parsed — dropping those rows.")
            df = df.dropna(subset=[self.date_col])

        logger.info(f"  Date range: {df[self.date_col].min()} -> {df[self.date_col].max()}")
        logger.info(f"  States found: {df[self.state_col].nunique()}")
        return df

    # ── Step 2: Aggregate ─────────────────────────────────────────

    def aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate total sales per State × Date
        (sum across categories if multiple exist).
        """
        agg = (
            df.groupby([self.state_col, self.date_col])[self.target_col]
            .sum()
            .reset_index()
        )
        agg.columns = ["State", "Date", "Sales"]
        agg = agg.sort_values(["State", "Date"]).reset_index(drop=True)
        logger.info(f"  Post-aggregation shape: {agg.shape}")
        return agg

    # ── Step 3: Per-state cleaning + resampling ───────────────────

    def process_states(self, agg: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Returns a dict { state_name → weekly pd.Series }.
        Each series is resampled, interpolated, and outlier-cleaned.
        """
        states = {}
        all_states = agg["State"].unique()
        logger.info(f"Processing {len(all_states)} states at freq={self.freq}")

        for state in all_states:
            state_df = agg[agg["State"] == state].set_index("Date")["Sales"]
            state_df = state_df.sort_index()

            # Remove duplicate dates (keep mean)
            state_df = state_df.groupby(state_df.index).mean()

            # Resample to weekly with interpolation
            state_df = (
                state_df
                .resample(self.freq)
                .interpolate(method=self.interp)
                .ffill()
                .bfill()
            )

            # Outlier treatment
            state_df = treat_outliers(
                state_df,
                method=self.outlier_method,
                multiplier=self.iqr_mult,
                threshold=self.z_thresh,
            )

            try:
                validate_series(state_df, min_length=10)
            except ValueError as e:
                logger.warning(f"  Skipping {state}: {e}")
                continue

            states[state] = state_df
            logger.debug(f"  {state}: {len(state_df)} weekly points")

        logger.info(f"  Successfully processed {len(states)} states.")
        return states

    # ── Step 4: Persist ───────────────────────────────────────────

    def save_processed(self, states: Dict[str, pd.Series]):
        """Save each state's series to parquet for fast I/O."""
        for state, series in states.items():
            safe = state.replace(" ", "_").replace("/", "-").lower()
            path = self.processed_path / f"{safe}.parquet"
            df = series.reset_index()
            df.columns = ["Date", "Sales"]
            df.to_parquet(path, index=False)
        logger.info(f"Saved {len(states)} state files to {self.processed_path}")

    def load_processed(self, state: str) -> pd.Series:
        """Load a processed state series from parquet."""
        safe = state.replace(" ", "_").replace("/", "-").lower()
        path = self.processed_path / f"{safe}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"No processed data for state '{state}'. Run pipeline first.")
        df = pd.read_parquet(path)
        s = df.set_index("Date")["Sales"]
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    def list_processed_states(self):
        """Return list of state names that have been processed."""
        files = list(self.processed_path.glob("*.parquet"))
        return [
            f.stem.replace("_", " ").title()
            for f in files
        ]

    # ── Master run ────────────────────────────────────────────────

    def run(self, raw_path: Optional[str] = None) -> Dict[str, pd.Series]:
        """Full pipeline: load → aggregate → clean → save → return."""
        if raw_path:
            self.raw_path = Path(raw_path)
        df = self.load_raw()
        agg = self.aggregate(df)
        states = self.process_states(agg)
        self.save_processed(states)
        logger.info("[DONE] Data pipeline complete.")
        return states
