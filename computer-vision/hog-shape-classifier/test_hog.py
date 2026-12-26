"""Unit tests for HOG Descriptor & Shape Classification pipeline."""

import unittest
import numpy as np

from shape_dataset import generate_shape_dataset, CLASS_NAMES
from hog_extractor import HOGDescriptor
from shape_classifier import train_and_compare_vision_models


class TestShapeDataset(unittest.TestCase):
    def test_dataset_shape_and_balance(self):
        imgs, labels, names = generate_shape_dataset(n_samples_per_class=20, image_size=32, random_state=1)
        self.assertEqual(imgs.shape, (80, 32, 32))
        self.assertEqual(names, CLASS_NAMES)
        self.assertTrue(np.all(np.bincount(labels) == 20))

    def test_dataset_validation_errors(self):
        with self.assertRaises(ValueError):
            generate_shape_dataset(n_samples_per_class=2)
        with self.assertRaises(ValueError):
            generate_shape_dataset(image_size=8)


class TestHOGDescriptor(unittest.TestCase):
    def test_feature_dimension_and_l2_hys_bounds(self):
        hog = HOGDescriptor(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        img = np.random.RandomState(0).uniform(0, 255, size=(32, 32))
        vec = hog.extract(img)
        self.assertEqual(vec.shape, (324,))
        self.assertTrue(np.all(vec >= 0.0))
        self.assertLessEqual(float(np.max(vec)), 1.0)

    def test_scale_invariance_property(self):
        hog = HOGDescriptor(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), transform_sqrt=False)
        imgs, _, _ = generate_shape_dataset(n_samples_per_class=10, image_size=32, random_state=5)
        v1 = hog.extract(imgs[0])
        v2 = hog.extract(imgs[0] * 0.5)
        cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        self.assertGreater(cos_sim, 0.999)

    def test_hog_outperforms_raw_pixels(self):
        results = train_and_compare_vision_models(n_samples_per_class=100, test_size=0.25, random_state=42)
        raw_acc = results["benchmarks"]["RawPixels + LinearSVC"]["accuracy"]
        hog_acc = results["benchmarks"]["HOG + LinearSVC"]["accuracy"]
        self.assertGreaterEqual(hog_acc, 0.95)
        self.assertGreaterEqual(hog_acc, raw_acc)


if __name__ == "__main__":
    unittest.main()
