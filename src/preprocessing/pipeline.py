"""
Preprocessing pipeline for gaming income anomaly detection.

Handles:
  1. Loading & validating raw data
  2. Missing value imputation
  3. Outlier capping (Winsorization at 1st/99th percentile)
  4. Feature engineering (derived behavioral ratios)
  5. Scaling (RobustScaler — handles outliers well)
  6. Train/test split with stratification
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
import os, sys, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import FEATURE_COLUMNS, LABEL_COLUMN, PROCESSED_DIR


# ─── Step 1: Load & validate ─────────────────────────────────────────────────

def load_and_validate(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} cols from {os.path.basename(path)}")

    missing = df[FEATURE_COLUMNS].isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"Missing values found:\n{missing}")
    else:
        print("No missing values.")

    return df


# ─── Step 2: Impute missing values ───────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in FEATURE_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            if df[col].dtype in [np.float64, np.int64]:
                df[col].fillna(df[col].median(), inplace=True)
    return df


# ─── Step 3: Winsorize (cap extreme outliers) ─────────────────────────────────

def winsorize(df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    df = df.copy()
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            lo = df[col].quantile(lower)
            hi = df[col].quantile(upper)
            df[col] = df[col].clip(lo, hi)
    return df


# ─── Step 4: Feature engineering (derived features) ──────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Engagement consistency: sessions per day over 30d
    df["session_frequency_30d"] = df["session_count_30d"] / 30.0

    # Session intensity: mean × count (overall engagement volume)
    df["session_intensity"] = df["session_duration_mean"] * df["session_count_30d"]

    # Loss-chasing index: low win/loss ratio × high deposit velocity
    df["loss_chasing_index"] = (
        (1 / (df["win_loss_ratio"] + 1e-6)) * df["deposit_velocity_spike"]
    )

    # Income fragmentation ratio: net income per withdrawal
    # High = legitimate (big wins, few withdrawals)
    # Low and many withdrawals = smurfing
    df["income_per_withdrawal"] = df["net_income_30d"] / (df["withdrawal_count_30d"] + 1)

    # P2P intensity: trade value per trade (high = asset laundering risk)
    df["p2p_value_per_trade"] = df["p2p_trade_value"] / (df["p2p_trade_count"] + 1)

    # Deposit-to-session ratio: deposits per session (high = desperate depositing)
    df["deposits_per_session"] = df["deposit_count_30d"] / (df["session_count_30d"] + 1)

    # Game diversity ratio: unique games / session count (high = cycling accounts)
    df["game_diversity_ratio"] = df["unique_games_played"] / (df["session_count_30d"] + 1)

    return df


# ─── Step 5: Scale features ───────────────────────────────────────────────────

def scale_features(df_train: pd.DataFrame,
                   df_test: pd.DataFrame,
                   feature_cols: list) -> tuple:
    """
    Fits RobustScaler on train, applies to both.
    RobustScaler uses median/IQR — far more robust to outliers than StandardScaler.
    """
    scaler = RobustScaler()
    df_train = df_train.copy()
    df_test  = df_test.copy()

    df_train[feature_cols] = scaler.fit_transform(df_train[feature_cols])
    df_test[feature_cols]  = scaler.transform(df_test[feature_cols])

    return df_train, df_test, scaler


# ─── Step 6: Train/test split ────────────────────────────────────────────────

def split_data(df: pd.DataFrame,
               test_size: float = 0.2,
               random_state: int = 42) -> tuple:
    """Stratified split to preserve class proportions."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[LABEL_COLUMN],
        random_state=random_state,
    )
    print(f"Train: {len(train)} rows | Test: {len(test)} rows")
    print(f"Train label dist: {train[LABEL_COLUMN].value_counts().to_dict()}")
    print(f"Test  label dist: {test[LABEL_COLUMN].value_counts().to_dict()}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ─── Master pipeline ──────────────────────────────────────────────────────────

def run_pipeline(raw_path: str, save: bool = True) -> dict:
    print("=" * 60)
    print("PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Load
    df = load_and_validate(raw_path)

    # 2. Impute
    print("\n[Step 2] Imputing missing values...")
    df = impute_missing(df)

    # 3. Winsorize
    print("[Step 3] Winsorizing outliers (1st–99th percentile)...")
    df = winsorize(df)

    # 4. Feature engineering
    print("[Step 4] Engineering derived features...")
    df = engineer_features(df)
    derived_cols = [
        "session_frequency_30d", "session_intensity", "loss_chasing_index",
        "income_per_withdrawal", "p2p_value_per_trade",
        "deposits_per_session", "game_diversity_ratio",
    ]
    all_features = FEATURE_COLUMNS + derived_cols
    print(f"  Total features: {len(all_features)} ({len(derived_cols)} derived)")

    # 5. Split
    print("\n[Step 5] Splitting train/test (80/20 stratified)...")
    df_train, df_test = split_data(df)

    # 6. Scale
    print("\n[Step 6] Scaling with RobustScaler...")
    df_train_scaled, df_test_scaled, scaler = scale_features(
        df_train, df_test, all_features
    )

    result = {
        "df_train": df_train_scaled,
        "df_test":  df_test_scaled,
        "all_features": all_features,
        "scaler": scaler,
        "raw_shape": df.shape,
    }

    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        df_train_scaled.to_csv(PROCESSED_DIR / "train.csv", index=False)
        df_test_scaled.to_csv(PROCESSED_DIR / "test.csv", index=False)

        # Save feature list
        with open(PROCESSED_DIR / "feature_list.json", "w") as f:
            json.dump(all_features, f, indent=2)

        print(f"\nSaved processed files to: {PROCESSED_DIR}")

    print("\nPipeline complete.")
    return result


if __name__ == "__main__":
    raw = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "data", "synthetic", "gaming_synthetic.csv"
    )
    results = run_pipeline(raw)
