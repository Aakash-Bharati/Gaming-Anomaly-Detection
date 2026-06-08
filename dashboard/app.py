"""
Streamlit Dashboard — Online Gaming Income Anomaly Detection System
Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import json, os, sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from config import RISK_LABELS, RISK_COLORS, FEATURE_COLUMNS, LABEL_COLUMN
from src.preprocessing.data_generator import generate_dataset
from src.preprocessing.pipeline import run_pipeline, engineer_features, winsorize, impute_missing
from src.models.anomaly_detectors import EnsembleAnomalyDetector, categorize_risk

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gaming Anomaly Detection",
    page_icon="🎮",
    layout="wide",
)

PALETTE = {0: "#27a745", 1: "#e74c3c", 2: "#f39c12"}

# ─── Load / cache data ────────────────────────────────────────────────────────
@st.cache_data
def load_or_generate():
    raw_path = os.path.join(BASE, "data", "synthetic", "gaming_synthetic.csv")
    if not os.path.exists(raw_path):
        generate_dataset(save=True)
    results = run_pipeline(raw_path, save=False)
    return results

@st.cache_resource
def train_model(X_train):
    det = EnsembleAnomalyDetector()
    det.fit(X_train, contamination=0.08)
    return det

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🎮 Gaming Anomaly Detection")
st.sidebar.markdown("**Online Gaming Income Anomaly Detection System**")
st.sidebar.markdown("Amity University Patna")
st.sidebar.divider()

page = st.sidebar.radio("Navigation", [
    "📊 Overview",
    "🔍 Detection Results",
    "👤 User Risk Profile",
    "📈 Feature Analysis",
    "ℹ️ About",
])

# ─── Load data ────────────────────────────────────────────────────────────────
with st.spinner("Loading data and training model..."):
    results      = load_or_generate()
    df_train     = results["df_train"]
    df_test      = results["df_test"]
    all_features = results["all_features"]

    X_train = df_train[all_features].values
    X_test  = df_test[all_features].values
    y_test  = df_test[LABEL_COLUMN].values

    detector    = train_model(X_train)
    scores_test = detector.anomaly_scores(X_test)
    flags_test  = detector.predict(X_test)
    df_results  = categorize_risk(df_test, flags_test, scores_test)

# ─── PAGE 1: Overview ─────────────────────────────────────────────────────────
if page == "📊 Overview":
    st.title("📊 System Overview")
    st.markdown("Real-time monitoring dashboard for gaming income anomaly detection.")

    # KPI row
    total    = len(df_results)
    n_anom   = int(flags_test.sum())
    n_behav  = int((df_results["risk_category"] == 1).sum())
    n_comp   = int((df_results["risk_category"] == 2).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Users Analyzed", f"{total:,}")
    c2.metric("Anomalies Detected",   f"{n_anom}",  delta=f"{n_anom/total*100:.1f}% of total", delta_color="inverse")
    c3.metric("🔴 Behavioral Risk",   f"{n_behav}", help="Loss-chasing / addiction pattern")
    c4.metric("🟡 Compliance Risk",   f"{n_comp}",  help="Smurfing / tax evasion pattern")

    st.divider()
    col1, col2 = st.columns(2)

    # Pie chart
    with col1:
        st.subheader("Risk Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        cats = df_results["risk_category"].value_counts().sort_index()
        vals   = [cats.get(i, 0) for i in range(3)]
        labels = [f"{RISK_LABELS[i]} ({vals[i]})" for i in range(3)]
        colors = [PALETTE[i] for i in range(3)]
        ax.pie(vals, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, pctdistance=0.75)
        ax.set_title("User Risk Categories")
        st.pyplot(fig)
        plt.close()

    # Score histogram
    with col2:
        st.subheader("Anomaly Score Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(scores_test[flags_test == 0], bins=25, alpha=0.6,
                color="#27a745", label="Normal", density=True)
        ax.hist(scores_test[flags_test == 1], bins=25, alpha=0.6,
                color="#e74c3c", label="Anomaly", density=True)
        ax.axvline(detector.threshold, color='black', linestyle='--',
                   linewidth=1.5, label=f'Threshold ({detector.threshold:.3f})')
        ax.set_xlabel("Ensemble Anomaly Score")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, alpha=0.2)
        st.pyplot(fig)
        plt.close()

# ─── PAGE 2: Detection Results ────────────────────────────────────────────────
elif page == "🔍 Detection Results":
    st.title("🔍 Detection Results")

    # PCA scatter
    st.subheader("PCA Projection of Feature Space")
    pca   = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (data, title) in zip(axes, [
        (y_test, "Ground Truth"),
        (df_results["risk_category"].values, "Model Predictions")
    ]):
        for lbl in sorted(np.unique(data)):
            mask = data == lbl
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=PALETTE[int(lbl)], label=RISK_LABELS[int(lbl)],
                       alpha=0.65, s=20, edgecolors='none')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Flagged users table
    st.subheader("Flagged Accounts")
    show_cols = ["user_id", "anomaly_score", "risk_category",
                 "win_loss_ratio", "deposit_velocity_spike",
                 "p2p_trade_count", "withdrawal_to_deposit_ratio",
                 "time_of_day_bias", "net_income_30d"]
    available = [c for c in show_cols if c in df_results.columns]
    flagged   = df_results[df_results["anomaly_flag"] == 1][available].copy()
    flagged["risk_label"] = flagged["risk_category"].map(RISK_LABELS)
    flagged["anomaly_score"] = flagged["anomaly_score"].round(4)
    st.dataframe(flagged.sort_values("anomaly_score", ascending=False).reset_index(drop=True),
                 use_container_width=True)

# ─── PAGE 3: User Risk Profile ────────────────────────────────────────────────
elif page == "👤 User Risk Profile":
    st.title("👤 Individual User Risk Profile")

    user_ids = df_results["user_id"].tolist() if "user_id" in df_results.columns else list(range(len(df_results)))
    flagged_ids = df_results[df_results["anomaly_flag"] == 1]["user_id"].tolist() \
                  if "user_id" in df_results.columns else []

    selected = st.selectbox("Select User ID", options=flagged_ids or user_ids)
    row = df_results[df_results["user_id"] == selected].iloc[0] \
          if "user_id" in df_results.columns else df_results.iloc[selected]

    cat   = int(row.get("risk_category", 0))
    score = float(row.get("anomaly_score", 0))

    col1, col2, col3 = st.columns(3)
    col1.metric("Risk Category", RISK_LABELS[cat])
    col2.metric("Anomaly Score", f"{score:.4f}")
    col3.metric("Flagged?", "Yes ⚠️" if row.get("anomaly_flag", 0) == 1 else "No ✅")

    st.divider()
    st.subheader("Key Behavioral Indicators")

    radar_features = [
        "win_loss_ratio", "deposit_velocity_spike", "time_of_day_bias",
        "withdrawal_to_deposit_ratio", "p2p_trade_count", "loss_chasing_index",
    ]
    present = [f for f in radar_features if f in row.index]
    vals    = [abs(float(row.get(f, 0))) for f in present]

    fig, ax = plt.subplots(figsize=(7, 3))
    colors  = ["#e74c3c" if v > 0.5 else "#27a745" for v in vals]
    bars    = ax.barh(present, vals, color=colors, alpha=0.8)
    ax.set_xlabel("Scaled Feature Value")
    ax.set_title(f"Risk Indicator Profile — {selected}")
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.4, label="Alert threshold")
    ax.legend()
    ax.grid(True, alpha=0.2, axis='x')
    st.pyplot(fig)
    plt.close()

# ─── PAGE 4: Feature Analysis ─────────────────────────────────────────────────
elif page == "📈 Feature Analysis":
    st.title("📈 Feature Analysis")

    key_feats = [f for f in [
        "loss_chasing_index", "time_of_day_bias", "win_loss_ratio",
        "deposit_velocity_spike", "p2p_trade_count",
        "withdrawal_to_deposit_ratio", "net_income_30d",
    ] if f in df_results.columns]

    selected_feat = st.selectbox("Select feature to explore", key_feats)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Box plot by risk category
    ax = axes[0]
    data_by_cat = [
        df_results[df_results["risk_category"] == i][selected_feat].dropna().values
        for i in range(3)
    ]
    bp = ax.boxplot(data_by_cat, patch_artist=True,
                    labels=[RISK_LABELS[i].split(":")[0] for i in range(3)])
    for patch, i in zip(bp['boxes'], range(3)):
        patch.set_facecolor(PALETTE[i])
        patch.set_alpha(0.7)
    ax.set_ylabel(selected_feat)
    ax.set_title(f"Distribution of {selected_feat} by Risk Category")
    ax.grid(True, alpha=0.2)

    # Histogram
    ax = axes[1]
    for i in range(3):
        subset = df_results[df_results["risk_category"] == i][selected_feat].dropna()
        ax.hist(subset, bins=20, alpha=0.55, color=PALETTE[i],
                label=RISK_LABELS[i], density=True)
    ax.set_xlabel(selected_feat)
    ax.set_ylabel("Density")
    ax.set_title("Feature Distribution Overlay")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Correlation heatmap
    st.subheader("Feature Correlation Matrix")
    corr_features = [f for f in key_feats if f in df_results.columns]
    corr = df_results[corr_features].corr()
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap")
    st.pyplot(fig)
    plt.close()

# ─── PAGE 5: About ────────────────────────────────────────────────────────────
elif page == "ℹ️ About":
    st.title("ℹ️ About This System")
    st.markdown("""
    ## Online Gaming Income Anomaly Detection System

    **Amity University Patna | Minor Project**

    | Detail | Value |
    |--------|-------|
    | Students | Aakash Bharati, Manasvi Kirti |
    | Guide | Mr. Abhinav Jha |
    | Batch | A45605223050 / A45605223059 |

    ---

    ### Problem Statement
    Online gaming platforms generate income for players through tournaments, item trading,
    and real-money gaming. Irregular income patterns may indicate **addictive behaviour**
    or **undisclosed taxable income** under Section 115BBJ of the Indian Income Tax Act.

    ### Methodology
    - **Isolation Forest** — Primary unsupervised anomaly detector
    - **One-Class SVM** — Complementary boundary-based detector
    - **Ensemble scoring** — Weighted combination (60% IF + 40% OC-SVM)
    - **Domain rule categorizer** — Classifies anomalies into Behavioral vs Compliance

    ### Risk Categories
    | Category | Signature |
    |----------|-----------|
    | 🔴 Behavioral (Addiction) | Loss-chasing, late-night play, deposit spikes, low withdrawal ratio |
    | 🟡 Compliance (Tax/Fraud) | Smurfing, high P2P trades, income fragmentation, many accounts |
    | 🟢 Normal | Balanced play, consistent income, regular hours |
    """)
