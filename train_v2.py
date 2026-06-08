"""
Phase 3+4 Training Runner
Ensemble (IF + OC-SVM + Autoencoder) + Full Explainability

Run: python train_v2.py
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from config import (FEATURE_COLUMNS, LABEL_COLUMN, RISK_LABELS,
                    RISK_COLORS, FIGURES_DIR, PROCESSED_DIR,
                    SYNTHETIC_DIR, SYNTHETIC_CONFIG)
from src.preprocessing.data_generator import generate_dataset
from src.preprocessing.pipeline import run_pipeline
from src.models.anomaly_detectors import categorize_risk, evaluate_detector
from src.models.autoencoder import EnsembleWithAutoencoder
from src.models.explainability import (explain_flagged_users,
                                        generate_user_explanation,
                                        permutation_feature_importance)

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

PALETTE = {0: "#27a745", 1: "#e74c3c", 2: "#f39c12"}

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*62)
print("  PHASE 3+4: ENSEMBLE TRAINING + EXPLAINABILITY")
print("═"*62)

# ── A. Data ───────────────────────────────────────────────────────────────────
print("\n[A] Loading / generating data...")
raw_path = os.path.join(BASE, "data", "synthetic", "gaming_synthetic.csv")
if not os.path.exists(raw_path):
    generate_dataset(save=True)

results      = run_pipeline(raw_path, save=True)
df_train     = results["df_train"]
df_test      = results["df_test"]
all_features = results["all_features"]

X_train = df_train[all_features].values
X_test  = df_test[all_features].values
y_train = df_train[LABEL_COLUMN].values
y_test  = df_test[LABEL_COLUMN].values

print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"  Features: {len(all_features)}")

# ── B. Train 3-model ensemble ─────────────────────────────────────────────────
print("\n[B] Training 3-model ensemble (IF + OC-SVM + Autoencoder)...")
ensemble = EnsembleWithAutoencoder()
ensemble.fit(X_train, y_train, contamination=0.08)

# ── C. Predict & evaluate ──────────────────────────────────────────────────────
print("\n[C] Evaluating on test set...")
scores_test = ensemble.anomaly_scores(X_test)
flags_test  = ensemble.predict(X_test)
votes_df    = ensemble.model_votes(X_test)

metrics = evaluate_detector(y_test, flags_test, scores_test,
                             label="3-Model Ensemble (IF+SVM+AE)")

print("\nPer-model vote agreement:")
print(votes_df[["isolation_forest","one_class_svm","autoencoder","ensemble_flag"]].sum())

# ── D. Risk categorization ────────────────────────────────────────────────────
print("\n[D] Categorizing anomaly types...")
df_results = categorize_risk(df_test, flags_test, scores_test)
cats = df_results["risk_category"].value_counts().sort_index()
for cat, count in cats.items():
    print(f"  {RISK_LABELS[cat]}: {count}")

# ── E. Explainability ─────────────────────────────────────────────────────────
print("\n[E] Running feature attribution analysis...")
expl = explain_flagged_users(
    df_results  = df_results,
    df_train    = df_train,
    X_test      = X_test,
    feature_names = all_features,
    ae_detector = ensemble.ae_detector,
    top_k       = 6,
)

print(f"\nGlobal feature importance (top 8):")
print(expl["global_importance"].head(8).to_string(index=False))

# Print sample explanations for 2 flagged users
flagged_users = list(expl["per_user"].keys())
print(f"\nSample explanations ({min(2, len(flagged_users))} users):")
for uid in flagged_users[:2]:
    print("\n" + generate_user_explanation(uid, expl["per_user"]))

# ── F. Visualizations ─────────────────────────────────────────────────────────
print("\n[F] Generating visualizations...")

# ── Fig 5: Model vote breakdown ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Per-Model Vote Analysis — 3-Model Ensemble", fontsize=13)

model_cols = ["isolation_forest", "one_class_svm", "autoencoder"]
model_labels = ["Isolation Forest", "One-Class SVM", "Autoencoder"]

for ax, col, lbl in zip(axes, model_cols, model_labels):
    y_true_bin = (y_test > 0).astype(int)
    model_flags = votes_df[col].values

    cm = confusion_matrix(y_true_bin, model_flags)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Normal","Anomaly"],
                yticklabels=["Normal","Anomaly"], ax=ax,
                cbar=False)
    tp = cm[1,1]; fn = cm[1,0]; fp = cm[0,1]; tn = cm[0,0]
    recall = tp/(tp+fn) if (tp+fn) > 0 else 0
    prec   = tp/(tp+fp) if (tp+fp) > 0 else 0
    ax.set_title(f"{lbl}\nPrec={prec:.2f}  Rec={recall:.2f}", fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

plt.tight_layout()
p5 = str(FIGURES_DIR / "fig5_model_votes.png")
plt.savefig(p5, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig5_model_votes.png")

# ── Fig 6: ROC curves for all models ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
y_true_bin = (y_test > 0).astype(int)

# Ensemble
fpr, tpr, _ = roc_curve(y_true_bin, scores_test)
auc = roc_auc_score(y_true_bin, scores_test)
ax.plot(fpr, tpr, lw=2, color="#533ab7", label=f"Ensemble (AUC={auc:.3f})")

# Individual models
model_scores = {
    "Isolation Forest": -ensemble.if_detector.model.score_samples(X_test),
    "One-Class SVM":    -ensemble.svm_detector.model.decision_function(X_test),
    "Autoencoder":       ensemble.ae_detector.reconstruction_errors(X_test),
}
colors = ["#e74c3c", "#f39c12", "#17a2b8"]
for (name, sc), col in zip(model_scores.items(), colors):
    fpr_m, tpr_m, _ = roc_curve(y_true_bin, sc)
    auc_m = roc_auc_score(y_true_bin, sc)
    ax.plot(fpr_m, tpr_m, lw=1.5, linestyle='--', color=col,
            label=f"{name} (AUC={auc_m:.3f})")

ax.plot([0,1],[0,1], 'k--', lw=0.8, alpha=0.4, label="Random")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Individual Models vs Ensemble", fontsize=12)
ax.legend(fontsize=9); ax.grid(True, alpha=0.2)
plt.tight_layout()
p6 = str(FIGURES_DIR / "fig6_roc_curves.png")
plt.savefig(p6, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig6_roc_curves.png")

# ── Fig 7: Global feature importance (SHAP-equivalent) ───────────────────────
gi = expl["global_importance"].head(15)
fig, ax = plt.subplots(figsize=(9, 5))
colors_bar = ["#e74c3c" if "loss_chasing" in f or "time_of_day" in f or "deposit_vel" in f
              else "#f39c12" if "p2p" in f or "income_per" in f or "diversity" in f
              else "#533ab7" for f in gi["feature"]]
bars = ax.barh(gi["feature"][::-1], gi["mean_attribution"][::-1],
               color=colors_bar[::-1], alpha=0.85, edgecolor='white', linewidth=0.5)
ax.set_xlabel("Mean Attribution Score")
ax.set_title("Feature Importance (SHAP-equivalent Attribution)", fontsize=12)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#e74c3c", alpha=0.85, label="Behavioral risk features"),
    Patch(facecolor="#f39c12", alpha=0.85, label="Compliance risk features"),
    Patch(facecolor="#533ab7", alpha=0.85, label="Shared / structural features"),
]
ax.legend(handles=legend_elements, fontsize=8, loc="lower right")
ax.grid(True, alpha=0.2, axis='x')
plt.tight_layout()
p7 = str(FIGURES_DIR / "fig7_feature_importance.png")
plt.savefig(p7, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig7_feature_importance.png")

# ── Fig 8: Per-user z-score heatmap (flagged users) ──────────────────────────
z_table   = expl["zscore_table"]
key_feats = [f for f in [
    "loss_chasing_index", "time_of_day_bias", "win_loss_ratio",
    "deposit_velocity_spike", "withdrawal_to_deposit_ratio",
    "p2p_trade_count", "net_income_30d", "income_per_withdrawal",
    "p2p_value_per_trade", "session_duration_mean", "game_diversity_ratio",
] if f in z_table.columns]

z_subset  = z_table[key_feats].head(20)   # show up to 20 flagged users
risk_cats = df_results[df_results["anomaly_flag"]==1]["risk_category"].values[:20]
y_labels  = [f"{'🔴' if c==1 else '🟡'} User {i+1}" for i, c in enumerate(risk_cats)]

fig, ax = plt.subplots(figsize=(13, max(4, len(z_subset)*0.4 + 2)))
sns.heatmap(
    z_subset.clip(-4, 4),
    annot=True, fmt=".1f", cmap="RdBu_r", center=0,
    vmin=-4, vmax=4,
    xticklabels=[f.replace("_","\n") for f in key_feats],
    yticklabels=y_labels,
    ax=ax, annot_kws={"size": 7},
    linewidths=0.3, linecolor='white'
)
ax.set_title("Z-Score Attribution Heatmap — Flagged Users\n"
             "(Red=above normal, Blue=below normal)", fontsize=11)
ax.set_xlabel("Feature"); ax.set_ylabel("Flagged User")
plt.tight_layout()
p8 = str(FIGURES_DIR / "fig8_zscore_heatmap.png")
plt.savefig(p8, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig8_zscore_heatmap.png")

# ── Fig 9: Autoencoder reconstruction error distribution ─────────────────────
ae_errors_test = ensemble.ae_detector.reconstruction_errors(X_test)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
for lbl, name in RISK_LABELS.items():
    mask = y_test == lbl
    ax.hist(ae_errors_test[mask], bins=25, alpha=0.6,
            color=PALETTE[lbl], label=name, density=True)
ax.axvline(ensemble.ae_detector.threshold_, color='black', linestyle='--',
           lw=1.5, label=f"AE threshold ({ensemble.ae_detector.threshold_:.3f})")
ax.set_xlabel("Reconstruction Error (MSE)")
ax.set_ylabel("Density")
ax.set_title("Autoencoder Reconstruction Error by Label", fontsize=11)
ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

ax = axes[1]
ax.scatter(scores_test, ae_errors_test,
           c=[PALETTE[int(y)] for y in y_test],
           alpha=0.5, s=18, edgecolors='none')
ax.axhline(ensemble.ae_detector.threshold_, color='red', linestyle='--',
           lw=1, label="AE threshold")
ax.axvline(ensemble.threshold_, color='navy', linestyle='--',
           lw=1, label="Ensemble threshold")
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=PALETTE[i],
           markersize=7, label=RISK_LABELS[i]) for i in range(3)
] + [Line2D([0],[0], linestyle='--', color='red', label="AE threshold"),
     Line2D([0],[0], linestyle='--', color='navy', label="Ensemble threshold")]
ax.legend(handles=legend_elements, fontsize=7)
ax.set_xlabel("Ensemble Anomaly Score")
ax.set_ylabel("AE Reconstruction Error")
ax.set_title("Ensemble Score vs AE Error (Scatter)", fontsize=11)
ax.grid(True, alpha=0.2)

plt.tight_layout()
p9 = str(FIGURES_DIR / "fig9_autoencoder_analysis.png")
plt.savefig(p9, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig9_autoencoder_analysis.png")

# ── Fig 10: Sample waterfall-style explanation for top 2 flagged users ────────
fig, axes = plt.subplots(1, min(2, len(flagged_users)), figsize=(14, 5))
if len(flagged_users) == 1:
    axes = [axes]

for ax, uid in zip(axes, flagged_users[:2]):
    info = expl["per_user"][uid]
    top_feats = info["top_features"]
    feat_names = [f[0].replace("_", "\n") for f in top_feats]
    attr_vals  = [f[1] for f in top_feats]
    bar_colors = ["#e74c3c" if v > 0 else "#2196F3" for v in attr_vals]

    ax.barh(feat_names[::-1], attr_vals[::-1],
            color=bar_colors[::-1], alpha=0.85, edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Attribution (+ = toward anomaly, - = toward normal)")
    cat = info["risk_category"]
    ax.set_title(f"{uid}\n{RISK_LABELS[cat]}\nScore: {info['anomaly_score']:.4f}",
                 fontsize=9)
    ax.grid(True, alpha=0.2, axis='x')

plt.suptitle("Per-User Feature Attribution (Waterfall-style)", fontsize=12, y=1.02)
plt.tight_layout()
p10 = str(FIGURES_DIR / "fig10_waterfall_explanations.png")
plt.savefig(p10, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: fig10_waterfall_explanations.png")

# ── G. Save full results ───────────────────────────────────────────────────────
# Save per-user explanations
expl_path = str(FIGURES_DIR.parent / "reports" / "explanations.json")
expl_serializable = {
    uid: {
        "risk_category": info["risk_category"],
        "risk_label":    RISK_LABELS[info["risk_category"]],
        "anomaly_score": round(info["anomaly_score"], 4),
        "top_features":  [[f, round(a, 4)] for f, a in info["top_features"]],
        "z_scores":      {k: round(v, 3) for k, v in info["z_scores"].items()
                          if abs(v) > 0.5},
    }
    for uid, info in expl["per_user"].items()
}
with open(expl_path, "w") as f:
    json.dump(expl_serializable, f, indent=2)
print(f"\nExplanations saved: {expl_path}")

# Save updated summary
summary_v2 = {
    "phase": "3+4 (Ensemble + Explainability)",
    "dataset": {
        "total_users": SYNTHETIC_CONFIG["n_normal_users"]
                       + SYNTHETIC_CONFIG["n_addiction_users"]
                       + SYNTHETIC_CONFIG["n_compliance_users"],
        "features": len(all_features),
    },
    "models": {
        "isolation_forest": {"weight": 0.40},
        "one_class_svm":    {"weight": 0.30},
        "autoencoder": {
            "weight": 0.30,
            "architecture": "64→32→8→32→64",
            "threshold_percentile": 95,
            "ae_threshold": round(float(ensemble.ae_detector.threshold_), 4),
        },
        "ensemble_threshold": round(float(ensemble.threshold_), 4),
    },
    "evaluation": metrics,
    "risk_breakdown": {RISK_LABELS[k]: int(v) for k, v in cats.items()},
    "explainability": {
        "method": "Z-Score + Reconstruction Attribution",
        "flagged_users_explained": expl["flagged_count"],
        "top_global_features": expl["global_importance"]["feature"].head(5).tolist(),
    },
    "figures": [p5, p6, p7, p8, p9, p10],
}

summary_path = str(FIGURES_DIR.parent / "reports" / "run_summary_v2.json")
with open(summary_path, "w") as f:
    json.dump(summary_v2, f, indent=2)

print(f"\n{'═'*62}")
print("  PHASE 3+4 COMPLETE")
print(f"{'═'*62}")
print(f"  F1-Score : {metrics['f1_score']}")
print(f"  AUC-ROC  : {metrics['auc_roc']}")
print(f"  Anomalies detected  : {flags_test.sum()} / {len(flags_test)}")
print(f"  Users explained     : {expl['flagged_count']}")
print(f"  Top feature         : {expl['global_importance']['feature'].iloc[0]}")
print(f"  Figures generated   : 6 (fig5–fig10)")
print(f"  Summary saved       : {summary_path}")
