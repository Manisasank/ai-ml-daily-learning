"""
HOG Evaluation Suite, Confusion Matrix & Illumination Invariance Analysis
Evaluates HOG vs raw-pixel classification reports and quantifies cosine
stability under contrast scaling.
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

try:
    from .shape_dataset import generate_shape_dataset
    from .hog_extractor import HOGDescriptor
    from .shape_classifier import train_and_compare_vision_models
except ImportError:
    from shape_dataset import generate_shape_dataset
    from hog_extractor import HOGDescriptor
    from shape_classifier import train_and_compare_vision_models


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D feature vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def evaluate_contrast_invariance(hog: HOGDescriptor) -> dict:
    """Compare raw pixel vs HOG stability when brightness & contrast shift."""
    imgs, _, _ = generate_shape_dataset(n_samples_per_class=10, image_size=32, random_state=7)
    base = imgs[0]
    dimmed = np.clip(base * 0.45 + 15.0, 0.0, 255.0)

    raw_sim = cosine_similarity(base.ravel(), dimmed.ravel())
    hog_sim = cosine_similarity(hog.extract(base), hog.extract(dimmed))
    return {"raw_cosine_similarity": round(raw_sim, 4), "hog_cosine_similarity": round(hog_sim, 4)}


if __name__ == "__main__":
    results = train_and_compare_vision_models(n_samples_per_class=160, test_size=0.25, random_state=42)
    y_test = results["y_test"]
    class_names = results["class_names"]
    benchmarks = results["benchmarks"]

    print("=" * 64)
    print("         HOG vs RAW-PIXEL VISION CLASSIFICATION REPORT")
    print("=" * 64)
    for model_name in ["RawPixels + LinearSVC", "HOG + LinearSVC"]:
        m = benchmarks[model_name]
        print(f"\n[{model_name}] Accuracy: {m['accuracy']:.2%} | Macro F1: {m['macro_f1']:.4f}")
        print(classification_report(y_test, m["y_pred"], target_names=class_names))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, m["y_pred"]))

    inv = evaluate_contrast_invariance(results["hog"])
    print("\n--- Illumination & Contrast Perturbation Stability ---")
    print(f"Raw Pixel Cosine Similarity : {inv['raw_cosine_similarity']:.4f}")
    print(f"HOG Feature Cosine Similarity: {inv['hog_cosine_similarity']:.4f}")
