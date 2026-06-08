"""
Anomaly detection models for gaming income anomaly detection.

Implements:
  1. Isolation Forest  — primary unsupervised anomaly detector
  2. One-Class SVM     — secondary detector, catches different anomaly shapes
  3. Ensemble scorer   — combines both via anomaly score averaging
  4. Risk categorizer  — maps anomaly + feature pattern → behavioral vs compliance
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score
)
import os, sys, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import (
    ISOLATION_FOREST_PARAMS, ONE_CLASS_SVM_PARAMS,
    THRESHOLDS, RISK_LABELS, LABEL_COLUMN
)


# ─── 1. Isolation Forest ──────────────────────────────────────────────────────

class IsolationForestDetector:
    """
    Isolation Forest: isolates anomalies by randomly partitioning data.
    Anomalies are isolated in fewer splits → shorter path length → lower score.
    Ideal for high-dimensional gaming data with no labeled fraud examples.
    """

    def __init__(self, params: dict = None):
        self.params = params or ISOLATION_FOREST_PARAMS
        self.model  = IsolationForest(**self.params)
        self.fitted = False

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        self.fitted = True
        print(f"Isolation Forest fitted on {X.shape[0]} samples, {X.shape[1]} features.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns -1 (anomaly) or 1 (normal)."""
        assert self.fitted, "Call fit() first."
        return self.model.predict(X)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Returns raw anomaly scores. Lower = more anomalous.
        We negate so higher = more anomalous (easier to interpret).
        """
        return -self.model.score_samples(X)

    def anomaly_flags(self, X: np.ndarray) -> np.ndarray:
        """Returns binary: 1 = anomaly, 0 = normal."""
        return (self.predict(X) == -1).astype(int)


# ─── 2. One-Class SVM ────────────────────────────────────────────────────────

class OneClassSVMDetector:
    """
    One-Class SVM: learns a tight boundary around normal data.
    Catches anomalies that Isolation Forest might miss (non-tree-separable shapes).
    Slower but complementary.
    """

    def __init__(self, params: dict = None):
        self.params = params or ONE_CLASS_SVM_PARAMS
        self.model  = OneClassSVM(**self.params)
        self.fitted = False

    def fit(self, X: np.ndarray) -> "OneClassSVMDetector":
        # Train ONLY on normal samples (unsupervised — no labels used)
        self.model.fit(X)
        self.fitted = True
        print(f"One-Class SVM fitted on {X.shape[0]} samples.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Decision function: negative = anomalous. We negate for consistency."""
        return -self.model.decision_function(X)

    def anomaly_flags(self, X: np.ndarray) -> np.ndarray:
        return (self.predict(X) == -1).astype(int)


# ─── 3. Ensemble scorer ───────────────────────────────────────────────────────

class EnsembleAnomalyDetector:
    """
    Combines Isolation Forest + One-Class SVM via normalized score averaging.
    An account is flagged if its ensemble score exceeds the threshold.
    """

    def __init__(self):
        self.if_detector  = IsolationForestDetector()
        self.svm_detector = OneClassSVMDetector()
        self.threshold    = None
        self.fitted       = False

    def fit(self, X: np.ndarray, contamination: float = 0.08):
        print("\n--- Training Isolation Forest ---")
        self.if_detector.fit(X)

        print("\n--- Training One-Class SVM ---")
        self.svm_detector.fit(X)

        # Set threshold at (1 - contamination) percentile of ensemble score
        scores = self._raw_scores(X)
        self.threshold = np.percentile(scores, (1 - contamination) * 100)
        self.fitted    = True
        print(f"\nEnsemble threshold set at: {self.threshold:.4f}")
        return self

    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Min-max normalize scores to [0, 1]."""
        lo, hi = arr.min(), arr.max()
        if hi == lo:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    def _raw_scores(self, X: np.ndarray) -> np.ndarray:
        if_scores  = self._normalize(self.if_detector.score_samples(X))
        svm_scores = self._normalize(self.svm_detector.score_samples(X))
        return 0.6 * if_scores + 0.4 * svm_scores   # IF weighted higher (more reliable)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        return self._raw_scores(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns 1 (anomaly) or 0 (normal)."""
        assert self.fitted
        scores = self._raw_scores(X)
        return (scores >= self.threshold).astype(int)


# ─── 4. Risk categorizer ─────────────────────────────────────────────────────

def categorize_risk(df: pd.DataFrame,
                    anomaly_flags: np.ndarray,
                    anomaly_scores: np.ndarray) -> pd.DataFrame:
    """
    For flagged anomalies, determine whether the pattern looks like:
      - Behavioral (addiction): loss-chasing, late-night, low withdrawal-to-deposit
      - Compliance (fraud/tax): smurfing, high P2P, income fragmentation

    Uses domain threshold rules (see config.py) on top of ML detection.
    This is the 'label assignment' step — pure ML cannot distinguish the two.
    """
    df = df.copy()
    df["anomaly_flag"]  = anomaly_flags
    df["anomaly_score"] = anomaly_scores
    df["risk_category"] = 0   # default: normal

    for idx in df.index[df["anomaly_flag"] == 1]:
        row = df.loc[idx]

        # --- Behavioral signals ---
        behavioral_score = 0
        if row.get("loss_chasing_index",    0) > 0.5:  behavioral_score += 2
        if row.get("time_of_day_bias",      0) > THRESHOLDS["late_night_session_frac"]:
            behavioral_score += 2
        if row.get("deposit_velocity_spike",0) > THRESHOLDS["deposit_spike_score_min"]:
            behavioral_score += 1
        if row.get("withdrawal_to_deposit_ratio", 1) < THRESHOLDS["withdrawal_ratio_addict_max"]:
            behavioral_score += 2
        if row.get("win_loss_ratio", 1) < THRESHOLDS["win_loss_ratio_addict_max"]:
            behavioral_score += 1

        # --- Compliance signals ---
        compliance_score = 0
        if row.get("p2p_trade_count",         0) >= THRESHOLDS["p2p_trade_compliance_min"]:
            compliance_score += 2
        if row.get("withdrawal_to_deposit_ratio", 0) > THRESHOLDS["withdrawal_ratio_smurf_min"]:
            compliance_score += 2
        if row.get("game_diversity_ratio",    0) > THRESHOLDS["game_diversity_smurf_min"]:
            compliance_score += 1
        if row.get("income_per_withdrawal",   0) < THRESHOLDS["income_per_wd_smurf_max"] and row.get("withdrawal_count_30d", 0) > THRESHOLDS["withdrawal_smurf_count_min"]:
            compliance_score += 2
        if row.get("win_loss_ratio",          0) > THRESHOLDS["win_loss_ratio_smurf_min"]:
            compliance_score += 1

        # Assign category
        if behavioral_score > compliance_score:
            df.at[idx, "risk_category"] = 1   # Behavioral
        elif compliance_score >= behavioral_score and (behavioral_score + compliance_score) > 0:
            df.at[idx, "risk_category"] = 2   # Compliance
        else:
            df.at[idx, "risk_category"] = 1   # Default flagged → behavioral

    return df


# ─── 5. Evaluation ───────────────────────────────────────────────────────────

def evaluate_detector(y_true: np.ndarray,
                      y_pred_binary: np.ndarray,
                      y_scores: np.ndarray = None,
                      label: str = "Model") -> dict:
    """
    Evaluates anomaly detection performance.
    y_true: 0 = normal, 1 = any anomaly (binary evaluation)
    """
    # Convert multi-class true labels to binary
    y_true_bin = (y_true > 0).astype(int)

    print(f"\n{'='*50}")
    print(f"EVALUATION — {label}")
    print(f"{'='*50}")
    print(classification_report(y_true_bin, y_pred_binary,
                                target_names=["Normal", "Anomaly"]))

    cm  = confusion_matrix(y_true_bin, y_pred_binary)
    f1  = f1_score(y_true_bin, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true_bin, y_scores) if y_scores is not None else None

    metrics = {
        "confusion_matrix": cm.tolist(),
        "f1_score": round(float(f1), 4),
        "auc_roc": round(float(auc), 4) if auc else None,
    }

    print(f"Confusion Matrix:\n{cm}")
    if auc:
        print(f"AUC-ROC: {auc:.4f}")

    return metrics
