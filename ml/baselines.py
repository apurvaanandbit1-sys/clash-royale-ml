import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ml.train import get_dataloaders


def calculate_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) for binary classification."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)
    for i in range(n_bins):
        in_bin = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            ece += (bin_size / total_samples) * np.abs(np.mean(y_true[in_bin]) - np.mean(y_prob[in_bin]))
    return float(ece)


def evaluate_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Computes Brier Score, ECE, and per-bin calibration stats."""
    bins = np.linspace(0, 1, n_bins + 1)
    bin_stats = []
    for i in range(n_bins):
        in_bin = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        bin_size = int(np.sum(in_bin))
        bin_stats.append({
            "bin": f"[{bins[i]:.1f}, {bins[i + 1]:.1f})",
            "samples": bin_size,
            "accuracy": float(np.mean(y_true[in_bin])) if bin_size > 0 else 0.0,
            "confidence": float(np.mean(y_prob[in_bin])) if bin_size > 0 else 0.0,
        })
    return {
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": calculate_ece(y_true, y_prob, n_bins=n_bins),
        "bin_statistics": bin_stats,
    }


class CRBaselineModel:
    """Unified baseline model interface."""

    def __init__(self):
        self.model = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        t0 = time.time()
        preds = self.predict(X_test)
        latency_ms = ((time.time() - t0) / len(X_test)) * 1000
        probs = self.predict_proba(X_test)
        cal = evaluate_calibration(y_test, probs)
        return {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1_score": float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "log_loss": float(log_loss(y_test, probs, labels=[0, 1])),
            "brier_score": float(cal["brier_score"]),
            "ece": float(cal["ece"]),
            "inference_latency_ms": latency_ms,
        }

    def save(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, filepath: str):
        with open(filepath, "rb") as f:
            self.model = pickle.load(f)


class RandomGuessModel(CRBaselineModel):
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.random.choice([0, 1], size=len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X)) * 0.5


class MajorityClassModel(CRBaselineModel):
    def __init__(self):
        super().__init__()
        self.majority_class = 1.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.majority_class = float(np.argmax(np.bincount(y_train.astype(int))))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X)) * self.majority_class

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X)) * self.majority_class


class LogisticRegressionModel(CRBaselineModel):
    def __init__(self, C: float = 0.1, max_iter: int = 1000, random_seed: int = 42):
        super().__init__()
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(C=C, max_iter=max_iter, random_state=random_seed)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class RandomForestModel(CRBaselineModel):
    def __init__(self, n_estimators: int = 100, max_depth: int = 6, random_seed: int = 42):
        super().__init__()
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_seed, n_jobs=-1)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class LightGBMModel(CRBaselineModel):
    def __init__(self, n_estimators: int = 100, max_depth: int = 4, learning_rate: float = 0.05, random_seed: int = 42):
        super().__init__()
        from lightgbm import LGBMClassifier
        self.model = LGBMClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_seed, n_jobs=-1, verbose=-1
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class MLPModel(CRBaselineModel):
    def __init__(self, hidden_layer_sizes: tuple = (64, 32), max_iter: int = 300, random_seed: int = 42):
        super().__init__()
        from sklearn.neural_network import MLPClassifier
        self.model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, random_state=random_seed)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def build_one_hot_vectors(loader, num_cards: int) -> tuple[np.ndarray, np.ndarray]:
    """Converts batched deck indices and trophy_diff into [N, 2*num_cards + 1] array."""
    X_list, y_list = [], []
    for batch in loader:
        p1_oh = torch.nn.functional.one_hot(batch["p1_deck"], num_classes=num_cards).sum(dim=1)
        p2_oh = torch.nn.functional.one_hot(batch["p2_deck"], num_classes=num_cards).sum(dim=1)
        X_list.append(torch.cat([p1_oh, p2_oh, batch["trophy_diff"]], dim=1).numpy())
        y_list.append(batch["target"].numpy())
    return np.vstack(X_list), np.vstack(y_list).squeeze()


def run_baselines_benchmark(dataset_path: str = "matches_with_features.parquet"):
    card_lib_path = PROJECT_ROOT / "artifacts" / "card_library.json"
    with open(card_lib_path, "r", encoding="utf-8") as f:
        num_cards = len(json.load(f))

    df = pd.read_parquet(PROJECT_ROOT / dataset_path)
    train_ldr, _val_ldr, test_ldr = get_dataloaders(df=df, card_library_path=card_lib_path, batch_size=256, seed=42, augment_prob=0.5)

    X_train, y_train = build_one_hot_vectors(train_ldr, num_cards)
    X_test, y_test = build_one_hot_vectors(test_ldr, num_cards)

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[:, -1] = scaler.fit_transform(X_train[:, -1].reshape(-1, 1)).squeeze()
    X_test_scaled[:, -1] = scaler.transform(X_test[:, -1].reshape(-1, 1)).squeeze()

    models = {
        "RandomGuess": (RandomGuessModel(), X_train, X_test),
        "MajorityClass": (MajorityClassModel(), X_train, X_test),
        "LogisticRegression": (LogisticRegressionModel(), X_train_scaled, X_test_scaled),
        "RandomForest": (RandomForestModel(), X_train, X_test),
        "LightGBM": (LightGBMModel(), X_train, X_test),
        "MLP": (MLPModel(), X_train_scaled, X_test_scaled),
    }

    for name, (model, X_tr, X_te) in models.items():
        model.fit(X_tr, y_train)
        metrics = model.evaluate(X_te, y_test)
        print(f"{name:20s} | Acc: {metrics['accuracy']:.4f} | AUC: {metrics['roc_auc']:.4f} | Brier: {metrics['brier_score']:.4f}")


if __name__ == "__main__":
    run_baselines_benchmark()
