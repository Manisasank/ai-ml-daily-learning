# 2D Convolutional Neural Network (CNN) From Scratch in NumPy

A complete, vectorized **2D Convolutional Neural Network (Conv2D, ReLU, MaxPool2D, Flatten, Dense, Softmax Cross-Entropy)** implemented entirely in pure NumPy without PyTorch or TensorFlow, verified with finite-difference numerical gradient checks and achieving **98.22% accuracy** on handwritten digits (`0–9`).

---

## 📌 Project Overview

Convolutional Neural Networks exploit spatial locality and translation equivariance via shared learnable filter kernels. This project implements the complete spatial forward and backpropagation computational graph from scratch:

1. **Vectorized Conv2D (`conv2d.py`):** Uses `numpy.lib.stride_tricks.sliding_window_view` and `np.einsum` for batched 4D convolutions `(N, C_in, H, W)` and exact analytical gradients $\nabla_W \mathcal{L}, \nabla_b \mathcal{L}, \nabla_X \mathcal{L}$ (verified against finite differences to $1.71 \times 10^{-9}$).
2. **Spatial & Dense Layers (`layers.py`):** Non-overlapping `MaxPool2D` with exact winning-index gradient routing, `ReLU`, `Flatten`, `Dense` with He initialization + Momentum SGD, and numerically stable `SoftmaxCrossEntropyLoss`.
3. **Sequential CNN Engine (`cnn_model.py`):** Stacks `Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool2D(2x2) -> Flatten -> Dense(128->48) -> ReLU -> Dense(48->10)` and trains with mini-batch Momentum SGD.
4. **Benchmark & Numerical Tests (`train_digits_cnn.py`, `test_cnn.py`):** Evaluates 10-class digit classification (`1,347` train / `450` test images), renders ASCII test digits, and validates analytical gradients.

---

## 🏗️ Architecture

```
deep-learning/cnn-conv2d-from-scratch/
├── conv2d.py            # Vectorized 2D Convolution layer & analytical backprop
├── layers.py            # MaxPool2D, ReLU, Flatten, Dense, SoftmaxCrossEntropyLoss
├── cnn_model.py         # SequentialCNN engine, Momentum SGD, & digits loader
├── train_digits_cnn.py  # 10-class evaluation report, confusion matrix, & ASCII digits
├── test_cnn.py          # Numerical gradient checks & end-to-end accuracy tests
└── README.md            # Mathematical derivations, benchmarks, & usage guide
```

---

## 📐 Mathematical Formulations

### 1. 2D Cross-Correlation / Convolution Forward Pass
$$(X * W)_{n, o, h, w} = b_o + \sum_{c=0}^{C_{\text{in}}-1} \sum_{k_y=0}^{K-1} \sum_{k_x=0}^{K-1} X^{\text{pad}}_{n, c, s\cdot h + k_y, s\cdot w + k_x} \cdot W_{o, c, k_y, k_x}$$

### 2. Analytical Weight & Input Gradients
$$\frac{\partial \mathcal{L}}{\partial W_{o, c, k_y, k_x}} = \sum_{n, h, w} \frac{\partial \mathcal{L}}{\partial Y_{n, o, h, w}} \cdot X^{\text{pad}}_{n, c, s\cdot h + k_y, s\cdot w + k_x}$$

### 3. Softmax Cross-Entropy Fused Gradient
$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}_n} = \frac{1}{N} \left(\operatorname{softmax}(\mathbf{z}_n) - \mathbf{y}_n^{\text{one-hot}}\right)$$

---

## 📊 Observed Benchmark Results (`sklearn.datasets.load_digits`, 0–9)

- **Train / Test Split:** `1,347` training images / `450` held-out test images (`8×8` normalized)
- **Conv2D Numerical Gradient Discrepancy:** **`1.71e-09`**
- **Epoch 15 Training Loss & Accuracy:** Loss **`0.0075`**, Train Accuracy **`99.93%`**
- **Held-Out Test Accuracy (450 digits):** **`98.22%`** (Macro F1: **`0.982`**)

---

## 🚀 Quickstart & Usage

### 1. Train & Evaluate CNN on Handwritten Digits (0–9)
```bash
python deep-learning/cnn-conv2d-from-scratch/train_digits_cnn.py
```

### 2. Run Gradient Verification & Unit Tests
```bash
python -m unittest discover -s deep-learning/cnn-conv2d-from-scratch -t deep-learning/cnn-conv2d-from-scratch -v
```
