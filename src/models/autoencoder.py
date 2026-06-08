"""
Autoencoder-based Anomaly Detector

Implements an autoencoder using sklearn's MLPRegressor.
Architecture mirrors the bottleneck design of LSTM autoencoders:
  Input (27) → Encoder [64 → 32 → 8] → Decoder [32 → 64] → Reconstruction (27)

How it works:
  - Trained ONLY on normal user data (unsupervised)
  - Learns to compress and reconstruct normal behavioral patterns
  - Anomalies (addiction/compliance users) have high reconstruction error
    because their patterns deviate from what the encoder learned
  - Threshold = 95th percentile of normal reconstruction errors

This mirrors the LSTM autoencoder described in the Light & Wonder / OGS paper,
adapted for tabular features instead of raw time-series sequences.
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
import os, sys, json, warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import AUTOENCODER_PARAMS, LABEL_COLUMN


class AutoencoderDetector:
    """
    MLP-based autoencoder for anomaly detection.

    Bottleneck architecture forces the network to learn a compressed
    latent representation of normal behavior. High reconstruction error
    signals a user whose behavior pattern was never seen during training.
    """

    def __init__(self, encoding_dim: int = 8, epochs: int = 200,
                 batch_size: int = 32, threshold_percentile: int = 95,
                 random_state: int = 42):
        self.encoding_dim          = encoding_dim
        self.epochs                = epochs
        self.batch_size            = batch_size
        self.threshold_percentile  = threshold_percentile
        self.random_state          = random_state
        self.threshold_            = None
        self.fitted                = False
        self.train_errors_         = None

        # Bottleneck MLP: encoder side compresses, decoder side reconstructs
        # hidden_layer_sizes = (encoder_L1, encoder_L2, bottleneck, decoder_L2, decoder_L1)
        self.model = MLPRegressor(
            hidden_layer_sizes=(64, 32, encoding_dim, 32, 64),
            activation='relu',
            solver='adam',
            max_iter=epochs,
            batch_size=batch_size,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            verbose=False,
            learning_rate_init=0.001,
        )

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "AutoencoderDetector":
        """
        Train only on NORMAL samples (label == 0).
        If y is None, trains on all provided data (assumes X is already filtered).
        """
        if y is not None:
            X_normal = X[y == 0]
            print(f"Autoencoder: training on {len(X_normal)} normal samples "
                  f"(excluded {len(X) - len(X_normal)} anomalies)")
        else:
            X_normal = X
            print(f"Autoencoder: training on {len(X_normal)} samples")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_normal, X_normal)   # target = input (reconstruction)

        # Compute reconstruction errors on training set
        self.train_errors_ = self._reconstruction_error(X_normal)

        # Set threshold at Nth percentile of normal errors
        self.threshold_ = np.percentile(self.train_errors_, self.threshold_percentile)
        self.fitted = True

        print(f"  Reconstruction error — mean: {self.train_errors_.mean():.4f}, "
              f"std: {self.train_errors_.std():.4f}")
        print(f"  Anomaly threshold ({self.threshold_percentile}th pct): "
              f"{self.threshold_:.4f}")
        print(f"  Stopped at iteration: {self.model.n_iter_}")
        return self

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Mean squared error per sample between input and reconstruction."""
        X_recon = self.model.predict(X)
        return np.mean((X - X_recon) ** 2, axis=1)

    def reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Public method: returns per-sample reconstruction error."""
        assert self.fitted, "Call fit() first."
        return self._reconstruction_error(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns binary: 1 = anomaly (high reconstruction error), 0 = normal."""
        errors = self._reconstruction_error(X)
        return (errors > self.threshold_).astype(int)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Normalized reconstruction error as anomaly score [0, 1].
        Uses the training error distribution as reference.
        """
        errors = self._reconstruction_error(X)
        lo = self.train_errors_.min()
        hi = max(self.train_errors_.max(), errors.max())
        if hi == lo:
            return np.zeros(len(errors))
        return np.clip((errors - lo) / (hi - lo), 0, 1)

    def get_feature_reconstruction_errors(self, X: np.ndarray,
                                          feature_names: list) -> pd.DataFrame:
        """
        Per-feature reconstruction error for each sample.
        Used by the explainability module to identify WHICH features
        drove a particular user's anomaly detection.
        """
        X_recon = self.model.predict(X)
        per_feature = (X - X_recon) ** 2    # shape: (n_samples, n_features)
        return pd.DataFrame(per_feature, columns=feature_names)


class EnsembleWithAutoencoder:
    """
    Three-model ensemble:
      - Isolation Forest   (40%)
      - One-Class SVM      (30%)
      - Autoencoder        (30%)

    Each model captures different anomaly geometries:
    - IF:   random partition-based, good for global outliers
    - OCSVM: kernel boundary-based, good for cluster-edge anomalies
    - AE:   reconstruction-based, good for sequential/pattern anomalies
    """

    def __init__(self):
        from src.models.anomaly_detectors import IsolationForestDetector, OneClassSVMDetector
        self.if_detector  = IsolationForestDetector()
        self.svm_detector = OneClassSVMDetector()
        self.ae_detector  = AutoencoderDetector()
        self.threshold_   = None
        self.fitted       = False

        # Model weights
        self.weights = {"if": 0.40, "svm": 0.30, "ae": 0.30}

    def fit(self, X: np.ndarray, y: np.ndarray,
            contamination: float = 0.08) -> "EnsembleWithAutoencoder":
        print("\n--- [1/3] Training Isolation Forest ---")
        self.if_detector.fit(X)

        print("\n--- [2/3] Training One-Class SVM ---")
        self.svm_detector.fit(X)

        print("\n--- [3/3] Training Autoencoder (bottleneck: "
              f"{self.ae_detector.encoding_dim}D) ---")
        self.ae_detector.fit(X, y)

        # Set ensemble threshold from training distribution
        raw = self._raw_scores(X)
        self.threshold_ = np.percentile(raw, (1 - contamination) * 100)
        self.fitted = True
        print(f"\nEnsemble threshold: {self.threshold_:.4f}")
        return self

    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        lo, hi = arr.min(), arr.max()
        if hi == lo:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    def _raw_scores(self, X: np.ndarray) -> np.ndarray:
        s_if  = self._normalize(self.if_detector.score_samples(X))
        s_svm = self._normalize(self.svm_detector.score_samples(X))
        s_ae  = self._normalize(self.ae_detector.reconstruction_errors(X))
        return (self.weights["if"]  * s_if  +
                self.weights["svm"] * s_svm +
                self.weights["ae"]  * s_ae)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        return self._raw_scores(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted
        return (self._raw_scores(X) >= self.threshold_).astype(int)

    def model_votes(self, X: np.ndarray) -> pd.DataFrame:
        """Returns per-model binary vote for each sample — useful for debugging."""
        return pd.DataFrame({
            "isolation_forest": self.if_detector.anomaly_flags(X),
            "one_class_svm":    self.svm_detector.anomaly_flags(X),
            "autoencoder":      self.ae_detector.predict(X),
            "ensemble_flag":    self.predict(X),
        })
