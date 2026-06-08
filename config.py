"""
config.py — Central configuration for the Online Gaming Income Anomaly Detection System.

Single source of truth for:
  - All filesystem paths
  - Dataset / synthetic generation settings
  - Feature definitions (raw + derived)
  - Model hyperparameters for all three detectors
  - Ensemble weights
  - Domain thresholds (Section 115BBJ, addiction signatures)
  - Risk label definitions and UI colours
  - Dashboard and reporting settings

Phase coverage:
  Phase 1  — paths, SYNTHETIC_CONFIG, FEATURE_COLUMNS
  Phase 2  — pipeline constants, DERIVED_FEATURE_COLUMNS
  Phase 3  — ISOLATION_FOREST_PARAMS, ONE_CLASS_SVM_PARAMS,
              AUTOENCODER_PARAMS, ENSEMBLE_WEIGHTS
  Phase 4  — THRESHOLDS, RISK_LABELS, RISK_COLORS, EXPLAINABILITY_CONFIG
  Phase 5  — DASHBOARD_CONFIG, REPORT_CONFIG
"""

import os
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════
# PHASE 1 — Project paths
# ═══════════════════════════════════════════════════════════════════

ROOT            = Path(__file__).parent
DATA_DIR        = ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
PROCESSED_DIR   = DATA_DIR / "processed"
SYNTHETIC_DIR   = DATA_DIR / "synthetic"
OUTPUTS_DIR     = ROOT / "outputs"
FIGURES_DIR     = OUTPUTS_DIR / "figures"
REPORTS_DIR     = OUTPUTS_DIR / "reports"
NOTEBOOKS_DIR   = ROOT / "notebooks"
DASHBOARD_DIR   = ROOT / "dashboard"
MODELS_DIR      = ROOT / "src" / "models"
PREPROC_DIR     = ROOT / "src" / "preprocessing"

# Key output file paths
SYNTHETIC_CSV       = SYNTHETIC_DIR  / "gaming_synthetic.csv"
TRAIN_CSV           = PROCESSED_DIR  / "train.csv"
TEST_CSV            = PROCESSED_DIR  / "test.csv"
FEATURE_LIST_JSON   = PROCESSED_DIR  / "feature_list.json"
EXPLANATIONS_JSON   = REPORTS_DIR    / "explanations.json"
SUMMARY_V1_JSON     = REPORTS_DIR    / "run_summary.json"
SUMMARY_V2_JSON     = REPORTS_DIR    / "run_summary_v2.json"

# ═══════════════════════════════════════════════════════════════════
# PHASE 2 — Data generation & pipeline
# ═══════════════════════════════════════════════════════════════════

SYNTHETIC_CONFIG = {
    "n_normal_users":      1500,   # legitimate gamers
    "n_addiction_users":    150,   # behavioral risk  (~8.7%)
    "n_compliance_users":    75,   # compliance risk  (~4.3%)
    "random_seed":           42,
    "simulation_days":       90,   # 3 months of history compressed into features
}

# Raw features output by data_generator.py
FEATURE_COLUMNS = [
    # ── Session behaviour ─────────────────────────────────────────
    "session_duration_mean",      # avg minutes per session (30-day window)
    "session_duration_std",       # volatility of session length
    "session_count_7d",           # sessions in last 7 days
    "session_count_30d",          # sessions in last 30 days
    # ── Win / loss financials ─────────────────────────────────────
    "win_loss_ratio",             # cumulative wins / cumulative losses
    "win_loss_volatility",        # week-over-week std of win/loss ratio
    # ── Deposits ──────────────────────────────────────────────────
    "deposit_count_30d",          # number of top-up transactions
    "deposit_amount_mean",        # mean deposit value (INR)
    "deposit_amount_std",         # std of deposit amounts
    "deposit_velocity_spike",     # normalised spike score [0,1]
    # ── Withdrawals / income ──────────────────────────────────────
    "withdrawal_count_30d",
    "withdrawal_to_deposit_ratio",
    "net_income_30d",             # withdrawals − deposits (signed)
    "income_volatility",          # std of weekly net income
    # ── P2P trading ───────────────────────────────────────────────
    "p2p_trade_count",
    "p2p_trade_value",            # total INR value of P2P trades
    # ── Behavioural metadata ──────────────────────────────────────
    "time_of_day_bias",           # 0 = balanced hours, 1 = all late-night
    "account_age_days",
    "unique_games_played",
    "in_game_purchase_amount",
]

# Derived features engineered in pipeline.py
DERIVED_FEATURE_COLUMNS = [
    "session_frequency_30d",      # session_count_30d / 30
    "session_intensity",          # mean_duration × count (engagement volume)
    "loss_chasing_index",         # (1/win_loss_ratio) × deposit_velocity_spike
    "income_per_withdrawal",      # net_income / (withdrawal_count + 1)
    "p2p_value_per_trade",        # p2p_trade_value / (p2p_trade_count + 1)
    "deposits_per_session",       # deposit_count / (session_count + 1)
    "game_diversity_ratio",       # unique_games / (session_count + 1)
]

ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS  # 27 total

LABEL_COLUMN = "risk_label"   # 0 = normal, 1 = behavioral, 2 = compliance

PIPELINE_CONFIG = {
    "winsorize_lower":     0.01,   # 1st  percentile cap
    "winsorize_upper":     0.99,   # 99th percentile cap
    "test_size":           0.20,   # 80/20 stratified split
    "random_state":        42,
    "scaler":              "RobustScaler",   # median/IQR — robust to outliers
}

# ═══════════════════════════════════════════════════════════════════
# PHASE 3 — Model hyperparameters & ensemble
# ═══════════════════════════════════════════════════════════════════

ISOLATION_FOREST_PARAMS = {
    "n_estimators":  200,
    "contamination": 0.08,    # expected anomaly fraction
    "max_samples":   "auto",
    "random_state":  42,
}

ONE_CLASS_SVM_PARAMS = {
    "kernel": "rbf",
    "nu":     0.08,           # upper bound on training error fraction
    "gamma":  "scale",
}

AUTOENCODER_PARAMS = {
    "encoding_dim":          8,    # bottleneck dimensionality
    "hidden_layers":        (64, 32, 8, 32, 64),   # full MLP architecture
    "epochs":               200,
    "batch_size":            32,
    "learning_rate":       0.001,
    "early_stopping_patience": 15,
    "threshold_percentile":  95,   # MSE above 95th pct of normal = anomaly
    "activation":          "relu",
    "random_state":          42,
}

# Ensemble weighted combination (must sum to 1.0)
ENSEMBLE_WEIGHTS = {
    "isolation_forest": 0.40,   # most reliable for global outliers
    "one_class_svm":    0.30,   # boundary-based, catches cluster-edge anomalies
    "autoencoder":      0.30,   # reconstruction-based, catches pattern anomalies
}

CONTAMINATION = 0.08   # shared contamination estimate across models

# ═══════════════════════════════════════════════════════════════════
# PHASE 4 — Domain thresholds & risk categorization
# ═══════════════════════════════════════════════════════════════════

THRESHOLDS = {
    # Behavioral (addiction) signals
    "loss_chasing_index_min":       0.5,   # loss_chasing_index > 0.5
    "late_night_session_frac":      0.5,   # >50% sessions after midnight
    "deposit_spike_score_min":      0.5,   # deposit_velocity_spike > 0.5
    "withdrawal_ratio_addict_max":  0.3,   # wd/dep < 30% (rarely cashing out)
    "win_loss_ratio_addict_max":    0.7,   # win/loss < 0.7 (consistently losing)
    # Compliance (tax/fraud) signals
    "p2p_trade_compliance_min":    10,    # ≥10 P2P trades triggers compliance check
    "withdrawal_ratio_smurf_min":   2.5,   # wd/dep > 2.5 (withdrawing >> depositing)
    "game_diversity_smurf_min":     0.3,   # high game diversity = account cycling
    "income_per_wd_smurf_max":    200,    # low income-per-withdrawal = fragmentation
    "withdrawal_smurf_count_min":  10,    # many small withdrawals
    "win_loss_ratio_smurf_min":     1.6,   # high win rate (bot / pro account)
    # India tax law
    "section_115bbj_rate":          0.30,  # 30% flat tax on net gaming winnings
    "section_115bbj_tds_threshold": 10000, # TDS deducted above ₹10,000 per game
}

# Explainability settings
EXPLAINABILITY_CONFIG = {
    "top_k_features":         6,    # top features per user explanation
    "zscore_clip":           10,    # cap z-scores at ±10σ
    "permutation_repeats":   10,    # repeats for permutation importance
    "attribution_ae_weight":  5,    # scalar weight on AE component in combined score
}

# ═══════════════════════════════════════════════════════════════════
# PHASE 5 — Risk labels, colours, dashboard & reporting
# ═══════════════════════════════════════════════════════════════════

RISK_LABELS = {
    0: "Normal",
    1: "High Risk: Behavioral (Addiction)",
    2: "High Risk: Compliance (Tax/Fraud)",
}

RISK_LABELS_SHORT = {
    0: "Normal",
    1: "Behavioral Risk",
    2: "Compliance Risk",
}

RISK_COLORS = {
    0: "#27a745",   # green
    1: "#e74c3c",   # red
    2: "#f39c12",   # amber
}

RISK_EMOJIS = {
    0: "🟢",
    1: "🔴",
    2: "🟡",
}

DASHBOARD_CONFIG = {
    "page_title":   "Gaming Anomaly Detection System",
    "page_icon":    "🎮",
    "layout":       "wide",
    "project_name": "Online Gaming Income Anomaly Detection System",
    "university":   "Amity University Patna",
    "students":     ["Aakash Bharati (A45605223050)", "Manasvi Kirti (A45605223059)"],
    "guide":        "Mr. Abhinav Jha",
    "pages": [
        "📊 Overview",
        "🔍 Detection Results",
        "🤖 Model Comparison",
        "👤 User Risk Profile",
        "🧠 Explainability",
        "📈 Feature Analysis",
        "ℹ️ About",
    ],
}

REPORT_CONFIG = {
    "title":        "Online Gaming Income Anomaly Detection System",
    "subtitle":     "Minor Project Report",
    "university":   "Amity University Patna",
    "department":   "Department of Computer Science & Engineering",
    "session":      "2023–2024",
    "students":     [
        {"name": "Aakash Bharati", "enrollment": "A45605223050"},
        {"name": "Manasvi Kirti",  "enrollment": "A45605223059"},
    ],
    "guide":        "Mr. Abhinav Jha",
    "figures_dir":  str(FIGURES_DIR),
    "reports_dir":  str(REPORTS_DIR),
}

# Key figure paths (generated by train_v2.py)
FIGURE_PATHS = {
    "pca_scatter":          FIGURES_DIR / "fig1_pca_scatter.png",
    "risk_distribution":    FIGURES_DIR / "fig2_risk_distribution.png",
    "feature_divergence":   FIGURES_DIR / "fig3_feature_divergence.png",
    "confusion_matrix_v1":  FIGURES_DIR / "fig4_confusion_matrix.png",
    "model_votes":          FIGURES_DIR / "fig5_model_votes.png",
    "roc_curves":           FIGURES_DIR / "fig6_roc_curves.png",
    "feature_importance":   FIGURES_DIR / "fig7_feature_importance.png",
    "zscore_heatmap":       FIGURES_DIR / "fig8_zscore_heatmap.png",
    "autoencoder_analysis": FIGURES_DIR / "fig9_autoencoder_analysis.png",
    "waterfall":            FIGURES_DIR / "fig10_waterfall_explanations.png",
}
