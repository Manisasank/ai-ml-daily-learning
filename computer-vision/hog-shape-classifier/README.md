# Histogram of Oriented Gradients (HOG) Feature Descriptor & Shape Classifier

A pure-NumPy implementation of the Dalal & Triggs **Histogram of Oriented Gradients (HOG)** feature descriptor paired with Linear SVM and Logistic Regression classifiers to recognize shifted, contrast-varied geometric shapes.

---

## 📌 Project Overview

Raw pixel intensities are fragile under translation shifts, background illumination offsets, and contrast scaling. **HOG** overcomes this by capturing local spatial edge-orientation distributions normalized across overlapping spatial blocks:

1. **Shifted Geometric Dataset (`shape_dataset.py`):** Generates 32×32 grayscale images across 4 shape classes (`circle`, `square`, `triangle`, `cross`) with random offsets (`±4 px`), background offsets, contrast variations, and sensor noise.
2. **HOG Feature Extractor (`hog_extractor.py`):** Pure-NumPy implementation of root/gamma compression, centered gradients ($G_x, G_y$), unsigned orientations $[0^\circ, 180^\circ)$ with **bilinear interpolation** across 9 bins, `8×8` pixel cells, and overlapping `2×2` cell blocks with **L2-Hys** normalization (`324` features per 32×32 image).
3. **Linear Classification Suite (`shape_classifier.py`):** Benchmarks `RawPixels + LinearSVC` (`1024` dims) against `HOG + LinearSVC` and `HOG + LogisticRegression` (`324` dims).
4. **Evaluation & Unit Tests (`evaluate_hog.py`, `test_hog.py`):** Confusion matrix analysis, illumination perturbation cosine stability check, and 5 unit tests.

---

## 🏗️ Architecture

```
computer-vision/hog-shape-classifier/
├── shape_dataset.py     # Shifted & contrast-varied 32x32 shape dataset generator
├── hog_extractor.py     # Pure-NumPy HOG descriptor (gradients, bilinear bins, L2-Hys)
├── shape_classifier.py  # LinearSVC & LogisticRegression pipeline comparison
├── evaluate_hog.py      # Confusion matrix report & contrast perturbation stability test
├── test_hog.py          # 5-test unittest verification suite
└── README.md            # Mathematical guide and benchmarks
```

---

## 📐 Mathematical Formulations

### 1. Centered Gradient Magnitude & Unsigned Orientation
$$G_x(y, x) = I(y, x+1) - I(y, x-1), \quad G_y(y, x) = I(y+1, x) - I(y-1, x)$$
$$M(y, x) = \sqrt{G_x^2 + G_y^2}, \quad \theta(y, x) = \operatorname{atan2}(G_y, G_x) \bmod 180^\circ$$

### 2. L2-Hys Block Normalization
$$\mathbf{v}' = \frac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \epsilon^2}}, \quad \mathbf{v}'' = \min(\mathbf{v}', 0.2), \quad \mathbf{v}_{\text{norm}} = \frac{\mathbf{v}''}{\sqrt{\|\mathbf{v}''\|_2^2 + \epsilon^2}}$$

---

## 📊 Observed Benchmark Results (160 Held-Out Images)

| Pipeline | Feature Dim | Test Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| **RawPixels + LinearSVC** | 1,024 | 87.50% | 0.8749 |
| **HOG + LinearSVC** | **324** | **100.00%** | **1.0000** |
| **HOG + LogisticRegression** | **324** | **100.00%** | **1.0000** |

*Illumination & Contrast Perturbation Stability (`0.45x + 15`): Raw Pixel Cosine Similarity = `0.9899` vs HOG Feature Cosine Similarity = `0.9997`.*

---

## 🚀 Quickstart & Usage

### 1. Run Evaluation Report & Confusion Matrix
```bash
python computer-vision/hog-shape-classifier/evaluate_hog.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s computer-vision/hog-shape-classifier -t computer-vision/hog-shape-classifier -v
```
