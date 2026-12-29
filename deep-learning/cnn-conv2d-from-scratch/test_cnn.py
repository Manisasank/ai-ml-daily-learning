"""Unit tests and finite-difference gradient checks for pure-NumPy 2D CNN."""

import unittest
import numpy as np

from conv2d import Conv2D
from layers import Dense, Flatten, MaxPool2D, ReLU, SoftmaxCrossEntropyLoss
from cnn_model import build_digits_cnn, load_digits_tensors


class TestCNNLayers(unittest.TestCase):
    def test_conv2d_numerical_gradients_weight_and_input(self):
        rng = np.random.RandomState(12)
        x = rng.randn(2, 2, 5, 5)
        d_out = rng.randn(2, 3, 5, 5)
        conv = Conv2D(in_channels=2, out_channels=3, kernel_size=3, stride=1, padding=1, random_state=12)

        conv.forward(x)
        d_x = conv.backward(d_out)

        eps = 1e-6
        # Check d_weights element
        orig_w = conv.weights[2, 1, 1, 2]
        conv.weights[2, 1, 1, 2] = orig_w + eps
        l_plus = float(np.sum(conv.forward(x) * d_out))
        conv.weights[2, 1, 1, 2] = orig_w - eps
        l_minus = float(np.sum(conv.forward(x) * d_out))
        conv.weights[2, 1, 1, 2] = orig_w
        self.assertAlmostEqual(float(conv.d_weights[2, 1, 1, 2]), (l_plus - l_minus) / (2 * eps), delta=1e-6)

        # Check d_input element
        orig_x = x[1, 0, 2, 3]
        x[1, 0, 2, 3] = orig_x + eps
        l_plus_x = float(np.sum(conv.forward(x) * d_out))
        x[1, 0, 2, 3] = orig_x - eps
        l_minus_x = float(np.sum(conv.forward(x) * d_out))
        x[1, 0, 2, 3] = orig_x
        self.assertAlmostEqual(float(d_x[1, 0, 2, 3]), (l_plus_x - l_minus_x) / (2 * eps), delta=1e-6)

    def test_maxpool_and_flatten_shapes(self):
        x = np.random.RandomState(3).randn(4, 6, 8, 8)
        pool = MaxPool2D(pool_size=2)
        flat = Flatten()
        pooled = pool.forward(x)
        self.assertEqual(pooled.shape, (4, 6, 4, 4))
        flattened = flat.forward(pooled)
        self.assertEqual(flattened.shape, (4, 96))
        back = pool.backward(flat.backward(np.ones_like(flattened)))
        self.assertEqual(back.shape, x.shape)

    def test_softmax_cross_entropy_gradient(self):
        logits = np.array([[2.0, 0.5, -1.0], [0.1, 1.5, 0.2]])
        targets = np.array([0, 1])
        loss_fn = SoftmaxCrossEntropyLoss()
        loss, probs = loss_fn.forward(logits, targets)
        self.assertGreater(loss, 0.0)
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-6)

        d_logits = loss_fn.backward()
        eps = 1e-6
        logits_p = logits.copy()
        logits_p[0, 1] += eps
        l_p, _ = loss_fn.forward(logits_p, targets)
        logits_m = logits.copy()
        logits_m[0, 1] -= eps
        l_m, _ = loss_fn.forward(logits_m, targets)
        self.assertAlmostEqual(float(d_logits[0, 1]), (l_p - l_m) / (2 * eps), delta=1e-6)


class TestDigitsCNNEndToEnd(unittest.TestCase):
    def test_cnn_achieves_high_accuracy_on_digits(self):
        X_tr, X_te, y_tr, y_te = load_digits_tensors(test_size=0.25, random_state=42)
        cnn = build_digits_cnn(n_classes=10, random_state=42)
        cnn.fit(X_tr, y_tr, epochs=12, batch_size=32, lr=0.04, momentum=0.9, verbose=False)
        acc = float(np.mean(cnn.predict(X_te) == y_te))
        self.assertGreaterEqual(acc, 0.96)


if __name__ == "__main__":
    unittest.main()
