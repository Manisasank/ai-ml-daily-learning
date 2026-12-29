"""
Handwritten Digits CNN Evaluation & Prediction Showcase
Trains the pure-NumPy 2D CNN on 8x8 handwritten digits (0-9), prints the
classification report & confusion matrix, and renders sample predictions.
"""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from .cnn_model import build_digits_cnn, load_digits_tensors
except ImportError:
    from cnn_model import build_digits_cnn, load_digits_tensors


def render_ascii_digit(image_2d: np.ndarray) -> str:
    """Render an 8x8 grayscale digit image using ASCII shading."""
    palette = " .:-=+*#%@"
    lines = []
    for row in image_2d:
        chars = [palette[min(len(palette) - 1, int(val * (len(palette) - 1)))] for val in row]
        lines.append("  " + "".join(c * 2 for c in chars))
    return "\n".join(lines)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_digits_tensors(test_size=0.25, random_state=42)
    cnn = build_digits_cnn(n_classes=10, random_state=42)

    print("=" * 64)
    print("       PURE-NUMPY 2D CNN HANDWRITTEN DIGITS BENCHMARK")
    print("=" * 64)
    cnn.fit(X_train, y_train, epochs=15, batch_size=32, lr=0.04, momentum=0.9, verbose=True)

    y_pred = cnn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nHeld-Out Test Accuracy ({len(y_test)} images): {acc:.2%}\n")
    print(classification_report(y_test, y_pred, digits=3))
    print("10x10 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Sample Test Digit Predictions ---")
    for idx in range(2):
        print(f"Sample #{idx + 1} | True Label: {y_test[idx]} | CNN Predicted: {y_pred[idx]}")
        print(render_ascii_digit(X_test[idx, 0]))
