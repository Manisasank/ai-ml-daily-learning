"""
HOG + Linear SVM Shape Classification Pipeline
Compares Histogram of Oriented Gradients descriptors against raw-pixel baselines
under spatial translations and contrast variations.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from .shape_dataset import generate_shape_dataset
    from .hog_extractor import HOGDescriptor
except ImportError:
    from shape_dataset import generate_shape_dataset
    from hog_extractor import HOGDescriptor


def train_and_compare_vision_models(
    n_samples_per_class: int = 160,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train raw-pixel and HOG-based shape classifiers and collect held-out metrics.
    """
    images, labels, class_names = generate_shape_dataset(
        n_samples_per_class=n_samples_per_class,
        image_size=32,
        random_state=random_state,
    )

    X_img_train, X_img_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, stratify=labels, random_state=random_state
    )

    # 1. Flattened raw pixel representation
    X_raw_train = X_img_train.reshape(len(X_img_train), -1)
    X_raw_test = X_img_test.reshape(len(X_img_test), -1)

    # 2. HOG feature extraction
    hog = HOGDescriptor(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    X_hog_train = hog.extract_batch(X_img_train)
    X_hog_test = hog.extract_batch(X_img_test)

    pipelines = {
        "RawPixels + LinearSVC": (
            Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(C=0.5, max_iter=5000, random_state=random_state))]),
            X_raw_train,
            X_raw_test,
        ),
        "HOG + LinearSVC": (
            Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(C=0.5, max_iter=5000, random_state=random_state))]),
            X_hog_train,
            X_hog_test,
        ),
        "HOG + LogisticReg": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=random_state))]),
            X_hog_train,
            X_hog_test,
        ),
    }

    benchmarks: Dict[str, Dict[str, Any]] = {}
    for name, (pipe, x_tr, x_te) in pipelines.items():
        pipe.fit(x_tr, y_train)
        y_pred = pipe.predict(x_te)
        benchmarks[name] = {
            "pipeline": pipe,
            "y_pred": y_pred,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "n_features": x_tr.shape[1],
        }

    return {
        "benchmarks": benchmarks,
        "y_test": y_test,
        "X_img_test": X_img_test,
        "class_names": class_names,
        "hog": hog,
    }


if __name__ == "__main__":
    results = train_and_compare_vision_models()
    print("Vision Classifier Comparison (Shifted & Contrast-Varied Shapes):")
    print(f"{'Model':<24s} {'Features':>10s} {'Accuracy':>12s} {'Macro F1':>12s}")
    print("-" * 60)
    for name, m in results["benchmarks"].items():
        print(f"{name:<24s} {m['n_features']:>10d} {m['accuracy']:>12.2%} {m['macro_f1']:>12.4f}")
