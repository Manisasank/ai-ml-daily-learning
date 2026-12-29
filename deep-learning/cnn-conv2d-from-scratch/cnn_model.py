"""
Sequential Convolutional Neural Network Engine & Digits Data Loader
Orchestrates 4D spatial forward/backward passes and mini-batch Momentum SGD.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

try:
    from .conv2d import Conv2D
    from .layers import Dense, Flatten, MaxPool2D, ReLU, SoftmaxCrossEntropyLoss
except ImportError:
    from conv2d import Conv2D
    from layers import Dense, Flatten, MaxPool2D, ReLU, SoftmaxCrossEntropyLoss


def load_digits_tensors(
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load sklearn 8x8 handwritten digits dataset shaped as (N, 1, 8, 8) normalized to [0, 1].
    """
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float64)[:, np.newaxis, :, :]
    labels = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, stratify=labels, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


class SequentialCNN:
    """Modular Sequential Convolutional Neural Network."""

    def __init__(self, layers: List[Any], random_state: int = 42) -> None:
        self.layers = layers
        self.loss_fn = SoftmaxCrossEntropyLoss()
        self.random_state = random_state
        self.loss_history_: List[float] = []
        self.acc_history_: List[float] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad: np.ndarray) -> None:
        d_cur = grad
        for layer in reversed(self.layers):
            d_cur = layer.backward(d_cur)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 0.04,
        momentum: float = 0.9,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Train CNN using mini-batch Stochastic Gradient Descent with Momentum."""
        rng = np.random.RandomState(self.random_state)
        n_samples = X_train.shape[0]
        self.loss_history_ = []
        self.acc_history_ = []

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            batch_losses = []
            correct = 0

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                xb = X_shuf[start:end]
                yb = y_shuf[start:end]

                logits = self.forward(xb)
                loss, probs = self.loss_fn.forward(logits, yb)
                batch_losses.append(loss)
                correct += int(np.sum(np.argmax(probs, axis=1) == yb))

                grad = self.loss_fn.backward()
                self.backward(grad)

                for layer in self.layers:
                    if hasattr(layer, "update_params"):
                        layer.update_params(lr=lr, momentum=momentum)

            mean_loss = float(np.mean(batch_losses))
            acc = correct / n_samples
            self.loss_history_.append(mean_loss)
            self.acc_history_.append(acc)

            if verbose and (epoch == 1 or epoch % max(1, epochs // 5) == 0):
                print(f"Epoch {epoch:2d}/{epochs} | Loss: {mean_loss:.4f} | Train Acc: {acc:.2%}")

        return {"loss": self.loss_history_, "accuracy": self.acc_history_}

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.forward(X)
        return np.argmax(logits, axis=1)


def build_digits_cnn(n_classes: int = 10, random_state: int = 42) -> SequentialCNN:
    """
    Architecture:
      Input (1x8x8) -> Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool2D(2x2) [8x4x4 = 128]
      -> Flatten -> Dense(128->48) -> ReLU -> Dense(48->10)
    """
    return SequentialCNN(
        layers=[
            Conv2D(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1, random_state=random_state),
            ReLU(),
            MaxPool2D(pool_size=2),
            Flatten(),
            Dense(in_features=128, out_features=48, random_state=random_state + 1),
            ReLU(),
            Dense(in_features=48, out_features=n_classes, random_state=random_state + 2),
        ],
        random_state=random_state,
    )


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = load_digits_tensors()
    cnn = build_digits_cnn(n_classes=10, random_state=42)
    print(f"Training pure-NumPy CNN on {len(X_tr)} 8x8 digit images...")
    cnn.fit(X_tr, y_tr, epochs=15, batch_size=32, lr=0.04, momentum=0.9, verbose=True)
    test_acc = float(np.mean(cnn.predict(X_te) == y_te))
    print(f"Held-out Test Accuracy ({len(X_te)} digits): {test_acc:.2%}")
