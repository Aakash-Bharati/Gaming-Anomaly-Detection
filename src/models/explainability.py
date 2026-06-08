"""
Feature Attribution & Explainability Module
(SHAP-equivalent implementation using available sklearn tools)

This module answers: "WHY was this account flagged?"

Three complementary attribution methods:
  1. Permutation Importance  — global feature ranking via score degradation
  2. Reconstruction Attribution — per-sample feature-level error from autoencoder
  3. Z-Score Attribution  — how far each feature deviates from the user's peer group

Together these approximate what SHAP TreeExplainer would give for tree-based models,
adapted to work with IsolationForest + OC-SVM + Autoencoder without the shap package.

Output format mirrors SHAP: positive value = pushes toward anomaly,
negative = pulls toward normal, magnitude = importance.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from scipy import stats
import os, sys, warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import RISK_LABELS, THRESHOLDS


# ─── Method 1: Global Permutation Feature Importance ─────────────────────────

def permutation_feature_importance(model_score_fn,
                                   X: np.ndarray,
                                   feature_names: list,
                                   n_repeats: int = 10,
                                   random_state: int = 42) -> pd.DataFrame:
    """
    Measures how much each feature contributes to the ensemble anomaly score.

    Algorithm:
      1. Compute baseline anomaly scores
      2. For each feature, shuffle its column and recompute scores
      3. Importance = mean increase in score variance when feature is permuted
         (if permuting a feature changes scores a lot → that feature matters)

    This is equivalent to SHAP's global feature importance bar chart.
    """
    rng = np.random.default_rng(random_state)
    baseline_scores = model_score_fn(X)
    baseline_mean   = baseline_scores.mean()

    importances = []
    for feat_idx in range(X.shape[1]):
        repeat_scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            rng.shuffle(X_perm[:, feat_idx])
            perm_scores = model_score_fn(X_perm)
            repeat_scores.append(perm_scores.mean() - baseline_mean)
        importances.append({
            "feature":    feature_names[feat_idx],
            "importance": float(np.mean(repeat_scores)),
            "std":        float(np.std(repeat_scores)),
        })

    df = pd.DataFrame(importances).sort_values("importance", ascending=False)
    df["importance_abs"] = df["importance"].abs()
    df["rank"] = range(1, len(df) + 1)
    return df.reset_index(drop=True)


# ─── Method 2: Per-Sample Reconstruction Attribution ─────────────────────────

def reconstruction_attribution(ae_detector,
                                X: np.ndarray,
                                feature_names: list,
                                user_indices: list = None) -> pd.DataFrame:
    """
    Uses the autoencoder's per-feature reconstruction error to explain
    WHICH features were hardest to reconstruct for each flagged user.

    High per-feature error means: "this aspect of the user's behavior
    is most unlike anything the model saw during training on normal users."

    This is the most locally faithful attribution — directly from the model.
    """
    feat_errors = ae_detector.get_feature_reconstruction_errors(X, feature_names)

    if user_indices is not None:
        feat_errors = feat_errors.iloc[user_indices].reset_index(drop=True)

    # Normalize per-row so attributions sum to 1 (proportional contribution)
    row_totals = feat_errors.sum(axis=1).replace(0, 1)
    normalized = feat_errors.div(row_totals, axis=0)

    return normalized


# ─── Method 3: Z-Score Attribution (Peer-Group Deviation) ────────────────────

def zscore_attribution(df_flagged: pd.DataFrame,
                       df_normal: pd.DataFrame,
                       feature_names: list) -> pd.DataFrame:
    """
    For each flagged user, compute how many standard deviations each feature
    deviates from the normal population's mean.

    Interpretation:
      z > +2  → unusually HIGH for that feature (e.g. p2p_trade_count >> normal)
      z < -2  → unusually LOW (e.g. withdrawal_to_deposit_ratio << normal)
      |z| indicates severity; sign indicates direction

    This mirrors SHAP's waterfall plot showing positive/negative pushes.
    """
    present = [f for f in feature_names if f in df_flagged.columns and f in df_normal.columns]
    normal_mean = df_normal[present].median()
    normal_std  = df_normal[present].std().replace(0, 1e-6)
    normal_std  = normal_std.clip(lower=1e-4)

    z_scores = (df_flagged[present] - normal_mean) / normal_std
    z_scores  = z_scores.clip(-10, 10)
    z_scores.index = range(len(z_scores))
    return z_scores


# ─── Master: explain_flagged_users ────────────────────────────────────────────

def explain_flagged_users(df_results: pd.DataFrame,
                          df_train: pd.DataFrame,
                          X_test: np.ndarray,
                          feature_names: list,
                          ae_detector,
                          top_k: int = 6) -> dict:
    """
    Generates a complete explanation package for all flagged users.

    Returns a dict with:
      - 'global_importance': DataFrame of feature importances across all anomalies
      - 'per_user': dict keyed by user_id with per-feature attribution
      - 'zscore_table': full z-score matrix for flagged users vs normal population
    """
    flagged_mask  = df_results["anomaly_flag"].values == 1
    flagged_idx   = np.where(flagged_mask)[0]
    df_flagged    = df_results.iloc[flagged_idx].copy()
    X_flagged     = X_test[flagged_idx]

    df_normal_train = df_train[df_train[df_train.columns[-1]] == 0] \
                      if "risk_label" in df_train.columns \
                      else df_train    # fallback: use all train

    # ── 1. Reconstruction attribution ─────────────────────────────────────────
    recon_attr = reconstruction_attribution(ae_detector, X_flagged, feature_names)

    # ── 2. Z-score attribution ────────────────────────────────────────────────
    z_scores = zscore_attribution(df_flagged, df_normal_train, feature_names)

    # ── 3. Combined per-user explanation ─────────────────────────────────────
    per_user = {}
    user_ids = df_flagged["user_id"].values if "user_id" in df_flagged.columns \
               else [f"user_{i}" for i in range(len(df_flagged))]

    for i, uid in enumerate(user_ids):
        # Get z-scores for this user
        z_row = z_scores.iloc[i] if i < len(z_scores) else pd.Series(dtype=float)

        # Get reconstruction attr for this user (if available)
        r_row = recon_attr.iloc[i] if i < len(recon_attr) else pd.Series(dtype=float)

        # Combine: weighted by |z| * reconstruction_contribution
        present_feats = [f for f in feature_names if f in z_row.index and f in r_row.index]
        combined = {}
        for f in present_feats:
            z    = float(z_row.get(f, 0))
            r    = float(r_row.get(f, 0))
            # Attribution = z-score × reconstruction weight
            # Sign from z (direction), magnitude from both
            combined[f] = z * (1 + r * 5)

        # Sort by absolute value, take top_k
        top_feats = sorted(combined.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]

        per_user[uid] = {
            "risk_category":  int(df_flagged.iloc[i].get("risk_category", 0)),
            "anomaly_score":  float(df_flagged.iloc[i].get("anomaly_score", 0)),
            "top_features":   top_feats,    # [(feature, attribution), ...]
            "z_scores":       {f: round(float(z_row.get(f, 0)), 3) for f in feature_names
                               if f in z_row.index},
        }

    # ── 4. Global importance: mean |attribution| across all flagged users ─────
    if per_user:
        all_attrs = {}
        for uid, info in per_user.items():
            for feat, attr in info["top_features"]:
                all_attrs.setdefault(feat, []).append(abs(attr))
        global_importance = pd.DataFrame([
            {"feature": f, "mean_attribution": np.mean(vals), "n_users": len(vals)}
            for f, vals in all_attrs.items()
        ]).sort_values("mean_attribution", ascending=False).reset_index(drop=True)
    else:
        global_importance = pd.DataFrame(columns=["feature", "mean_attribution", "n_users"])

    return {
        "global_importance": global_importance,
        "per_user":          per_user,
        "zscore_table":      z_scores,
        "flagged_count":     len(df_flagged),
    }


# ─── Text report generator ────────────────────────────────────────────────────

def generate_user_explanation(user_id: str, per_user_dict: dict) -> str:
    """
    Generates a human-readable explanation for a single flagged user.
    This is what would appear in a compliance officer's audit report.
    """
    if user_id not in per_user_dict:
        return f"No explanation found for {user_id}."

    info = per_user_dict[user_id]
    cat  = info["risk_category"]
    cat_name = RISK_LABELS.get(cat, "Unknown")
    score = info["anomaly_score"]

    lines = [
        f"── ANOMALY EXPLANATION: {user_id} ──",
        f"Risk Category : {cat_name}",
        f"Anomaly Score : {score:.4f}",
        f"",
        f"Top Contributing Features:",
    ]

    for rank, (feat, attr) in enumerate(info["top_features"], 1):
        direction = "↑ above normal" if attr > 0 else "↓ below normal"
        z = info["z_scores"].get(feat, 0)
        lines.append(f"  {rank}. {feat:<35} {direction}  (z={z:+.2f})")

    # Add domain interpretation
    lines.append("")
    if cat == 1:
        lines.append("Behavioral indicators consistent with:")
        lines.append("  · Loss-chasing: deposit spikes following losing sessions")
        lines.append("  · Late-night play concentration (>50% sessions post-midnight)")
        lines.append("  · Withdrawal-to-deposit ratio < 30% (rarely cashing out)")
    elif cat == 2:
        lines.append("Compliance indicators consistent with:")
        lines.append("  · Income fragmentation: many small withdrawals (smurfing)")
        lines.append("  · High P2P trade activity (asset value extraction)")
        lines.append("  · Win/loss ratio >> 1.6 with young account (botting / multi-account)")
        lines.append(f"  · Section 115BBJ flag: net income may be taxable at 30%")

    return "\n".join(lines)
