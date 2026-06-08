"""
Main training runner for the Gaming Income Anomaly Detection System.
Runs the full pipeline: generate → preprocess → train → evaluate → save results.
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from config import (
    FEATURE_COLUMNS, LABEL_COLUMN, RISK_LABELS, RISK_COLORS,
    SYNTHETIC_CONFIG, FIGURES_DIR, PROCESSED_DIR, SYNTHETIC_DIR
)
from src.preprocessing.data_generator import generate_dataset
from src.preprocessing.pipeline import run_pipeline
from src.models.anomaly_detectors import (
    EnsembleAnomalyDetector, categorize_risk, evaluate_detector
)

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ─── Step A: Generate synthetic data ─────────────────────────────────────────
print("\n" + "="*60)
print("STEP A — Generating synthetic dataset")
print("="*60)
raw_path = os.path.join(BASE, "data", "synthetic", "gaming_synthetic.csv")
df_raw = generate_dataset(save=True)


# ─── Step B: Preprocess ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP B — Running preprocessing pipeline")
print("="*60)
results = run_pipeline(raw_path, save=True)
df_train    = results["df_train"]
df_test     = results["df_test"]
all_features = results["all_features"]

X_train = df_train[all_features].values
X_test  = df_test[all_features].values
y_train = df_train[LABEL_COLUMN].values
y_test  = df_test[LABEL_COLUMN].values


# ─── Step C: Train ensemble detector ─────────────────────────────────────────
print("\n" + "="*60)
print("STEP C — Training ensemble anomaly detector")
print("="*60)
detector = EnsembleAnomalyDetector()
detector.fit(X_train, contamination=0.08)

# Evaluate on test set
scores_test = detector.anomaly_scores(X_test)
flags_test  = detector.predict(X_test)
metrics     = evaluate_detector(y_test, flags_test, scores_test, label="Ensemble (IF + OC-SVM)")


# ─── Step D: Risk categorization ──────────────────────────────────────────────
print("\n" + "="*60)
print("STEP D — Categorizing risk types")
print("="*60)
df_results = categorize_risk(df_test, flags_test, scores_test)

# Count risk categories
cats = df_results["risk_category"].value_counts().sort_index()
for cat, count in cats.items():
    print(f"  {RISK_LABELS[cat]}: {count}")


# ─── Step E: Visualizations ───────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP E — Generating visualizations")
print("="*60)

PALETTE = {0: "#27a745", 1: "#e74c3c", 2: "#f39c12"}

# ── Figure 1: PCA scatter of anomaly detection ────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_test)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Gaming Income Anomaly Detection — PCA Projection", fontsize=14, y=1.01)

# Ground truth
ax = axes[0]
for label, name in RISK_LABELS.items():
    mask = y_test == label
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=PALETTE[label], label=name, alpha=0.65, s=25, edgecolors='none')
ax.set_title("Ground Truth Labels", fontsize=11)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

# Model predictions
ax = axes[1]
pred_palette = {0: "#27a745", 1: "#e74c3c"}
pred_labels  = {0: "Predicted normal", 1: "Predicted anomaly"}
for flag in [0, 1]:
    mask = flags_test == flag
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=pred_palette[flag], label=pred_labels[flag],
               alpha=0.65, s=25, edgecolors='none')
ax.set_title("Model Predictions", fontsize=11)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig1_path = str(FIGURES_DIR / "fig1_pca_scatter.png")
plt.savefig(fig1_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: fig1_pca_scatter.png")


# ── Figure 2: Risk category breakdown ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Risk Category Distribution", fontsize=14)

# Pie chart
ax = axes[0]
cat_counts = [cats.get(i, 0) for i in range(3)]
cat_labels = [f"{RISK_LABELS[i]}\n({cat_counts[i]})" for i in range(3)]
colors_pie = [PALETTE[i] for i in range(3)]
wedges, texts, autotexts = ax.pie(
    cat_counts, labels=cat_labels, colors=colors_pie,
    autopct='%1.1f%%', startangle=90, pctdistance=0.75
)
for t in autotexts: t.set_fontsize(9)
ax.set_title("Risk Category Split (Test Set)", fontsize=11)

# Anomaly score distribution
ax = axes[1]
for flag in [0, 1]:
    mask = flags_test == flag
    ax.hist(scores_test[mask], bins=30, alpha=0.6,
            color=pred_palette[flag], label=pred_labels[flag], density=True)
ax.axvline(detector.threshold, color='black', linestyle='--', linewidth=1.5,
           label=f'Threshold ({detector.threshold:.3f})')
ax.set_xlabel("Ensemble Anomaly Score")
ax.set_ylabel("Density")
ax.set_title("Anomaly Score Distribution", fontsize=11)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

plt.tight_layout()
fig2_path = str(FIGURES_DIR / "fig2_risk_distribution.png")
plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: fig2_risk_distribution.png")


# ── Figure 3: Feature importance (behavioral vs compliance divergence) ─────────
key_features = [
    "loss_chasing_index", "time_of_day_bias", "win_loss_ratio",
    "deposit_velocity_spike", "p2p_trade_count",
    "withdrawal_to_deposit_ratio", "net_income_30d", "income_per_withdrawal"
]
present = [f for f in key_features if f in df_results.columns]

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(present))
width = 0.28

for i, (label, name) in enumerate(RISK_LABELS.items()):
    vals = [df_results[df_results["risk_category"] == label][f].mean() for f in present]
    ax.bar(x + (i - 1) * width, vals, width, label=name, color=PALETTE[label], alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels([f.replace("_", "\n") for f in present], fontsize=8)
ax.set_ylabel("Mean feature value (scaled)")
ax.set_title("Feature Divergence Across Risk Categories", fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
fig3_path = str(FIGURES_DIR / "fig3_feature_divergence.png")
plt.savefig(fig3_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: fig3_feature_divergence.png")


# ── Figure 4: Confusion matrix ────────────────────────────────────────────────
y_true_bin = (y_test > 0).astype(int)
cm = confusion_matrix(y_true_bin, flags_test)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Normal", "Anomaly"],
            yticklabels=["Normal", "Anomaly"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Ensemble Detector", fontsize=12)
plt.tight_layout()
fig4_path = str(FIGURES_DIR / "fig4_confusion_matrix.png")
plt.savefig(fig4_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: fig4_confusion_matrix.png")


# ─── Step F: Save results summary ─────────────────────────────────────────────
summary = {
    "dataset": {
        "total_users": len(df_raw),
        "normal": int(SYNTHETIC_CONFIG["n_normal_users"]),
        "addiction": int(SYNTHETIC_CONFIG["n_addiction_users"]),
        "compliance": int(SYNTHETIC_CONFIG["n_compliance_users"]),
        "features_total": len(all_features),
    },
    "model": {
        "type": "Ensemble (IF 60% + OC-SVM 40%)",
        "threshold": round(float(detector.threshold), 4),
        "contamination": 0.08,
    },
    "evaluation": metrics,
    "risk_breakdown": {
        RISK_LABELS[k]: int(v) for k, v in cats.items()
    },
    "figures": [fig1_path, fig2_path, fig3_path, fig4_path],
}

summary_path = str(FIGURES_DIR.parent / "reports" / "run_summary.json")
os.makedirs(os.path.dirname(summary_path), exist_ok=True)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nResults summary saved to: {summary_path}")
print("\n" + "="*60)
print("TRAINING COMPLETE")
print("="*60)
print(f"  F1-Score : {metrics['f1_score']}")
print(f"  AUC-ROC  : {metrics['auc_roc']}")
print(f"  Anomalies detected: {flags_test.sum()} / {len(flags_test)}")
