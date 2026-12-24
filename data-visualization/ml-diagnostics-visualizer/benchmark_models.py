"""
Synthetic Imbalanced Classification Benchmark & Model Probability Extractor
Generates realistic binary classification benchmarks and trains calibrated/uncalibrated
classifiers for diagnostic visualization.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def create_classification_split(
    n_samples: int = 2000,
    test_size: float = 0.25,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate an imbalanced binary classification dataset and return standardized splits.
    """
    if n_samples < 100:
        raise ValueError(f"n_samples must be >= 100, got {n_samples}")
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5, got {test_size}")

    X, y = make_classification(
        n_samples=n_samples,
        n_features=14,
        n_informative=8,
        n_redundant=3,
        weights=[0.72, 0.28],
        flip_y=0.04,
        class_sep=0.95,
        random_state=random_state,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_diagnostic_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    random_state: int = 42
) -> Dict[str, Dict[str, Any]]:
    """
    Train Logistic Regression, Random Forest, and Gradient Boosting models
    and collect test-set positive-class probabilities and discrete predictions.
    """
    candidates = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=120, max_depth=8, random_state=random_state
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.08, max_depth=3, random_state=random_state
        ),
    }

    outputs: Dict[str, Dict[str, Any]] = {}
    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        outputs[name] = {
            "model": clf,
            "y_proba": proba,
            "y_pred": preds,
        }
    return outputs


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = create_classification_split(n_samples=1500)
    suite = train_diagnostic_suite(X_tr, y_tr, X_te)
    print(f"Train samples: {len(y_tr)} | Test samples: {len(y_te)} | Positive rate: {np.mean(y_te):.2%}")
    for model_name, data in suite.items():
        mean_prob = float(np.mean(data["y_proba"]))
        print(f"  {model_name:<20s} -> mean predicted prob: {mean_prob:.4f}")
