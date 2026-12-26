"""
Histogram of Oriented Gradients (HOG) Feature Descriptor from Scratch
Pure NumPy implementation featuring gamma compression, centered spatial gradients,
bilinear orientation voting, and L2-Hys overlapping block normalization.
"""

from typing import Tuple
import numpy as np


class HOGDescriptor:
    """Dalal-Triggs Histogram of Oriented Gradients descriptor."""

    def __init__(
        self,
        orientations: int = 9,
        pixels_per_cell: Tuple[int, int] = (8, 8),
        cells_per_block: Tuple[int, int] = (2, 2),
        transform_sqrt: bool = True,
    ) -> None:
        if orientations <= 1:
            raise ValueError(f"orientations must be > 1, got {orientations}")
        if pixels_per_cell[0] <= 0 or pixels_per_cell[1] <= 0:
            raise ValueError("pixels_per_cell must be positive")
        if cells_per_block[0] <= 0 or cells_per_block[1] <= 0:
            raise ValueError("cells_per_block must be positive")

        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.transform_sqrt = transform_sqrt

    @staticmethod
    def compute_gradients(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute gradient magnitude and unsigned orientation in [0, 180)."""
        gx = np.zeros_like(image, dtype=np.float64)
        gy = np.zeros_like(image, dtype=np.float64)

        gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
        gx[:, 0] = image[:, 1] - image[:, 0]
        gx[:, -1] = image[:, -1] - image[:, -2]

        gy[1:-1, :] = image[2:, :] - image[:-2, :]
        gy[0, :] = image[1, :] - image[0, :]
        gy[-1, :] = image[-1, :] - image[-2, :]

        magnitude = np.hypot(gx, gy)
        angle = np.degrees(np.arctan2(gy, gx)) % 180.0
        return magnitude, angle

    def _build_cell_histograms(self, magnitude: np.ndarray, angle: np.ndarray) -> np.ndarray:
        """Bin pixel magnitudes into spatial cells with bilinear orientation voting."""
        h, w = magnitude.shape
        cy, cx = self.pixels_per_cell
        n_cells_y = h // cy
        n_cells_x = w // cx

        if n_cells_y < self.cells_per_block[0] or n_cells_x < self.cells_per_block[1]:
            raise ValueError(
                f"Image shape {(h, w)} too small for cell={self.pixels_per_cell}, block={self.cells_per_block}"
            )

        histograms = np.zeros((n_cells_y, n_cells_x, self.orientations), dtype=np.float64)
        bin_width = 180.0 / self.orientations

        for cell_y in range(n_cells_y):
            y0, y1 = cell_y * cy, (cell_y + 1) * cy
            for cell_x in range(n_cells_x):
                x0, x1 = cell_x * cx, (cell_x + 1) * cx
                cell_mag = magnitude[y0:y1, x0:x1].ravel()
                cell_ang = angle[y0:y1, x0:x1].ravel()

                # Bilinear interpolation between adjacent orientation bins
                exact_bin = cell_ang / bin_width
                low_bin = np.floor(exact_bin).astype(int) % self.orientations
                high_bin = (low_bin + 1) % self.orientations
                high_weight = exact_bin - np.floor(exact_bin)
                low_weight = 1.0 - high_weight

                np.add.at(histograms[cell_y, cell_x], low_bin, cell_mag * low_weight)
                np.add.at(histograms[cell_y, cell_x], high_bin, cell_mag * high_weight)

        return histograms

    @staticmethod
    def _l2_hys_normalize(block_vec: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Apply L2-Hys normalization (L2 norm, clip at 0.2, renormalize)."""
        norm1 = np.sqrt(np.sum(block_vec ** 2) + eps ** 2)
        clipped = np.minimum(block_vec / norm1, 0.2)
        norm2 = np.sqrt(np.sum(clipped ** 2) + eps ** 2)
        return clipped / norm2

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract flattened 1D HOG descriptor vector for a single 2D grayscale image.
        """
        if image.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")

        img = image.astype(np.float64, copy=True)
        if self.transform_sqrt:
            img = np.sqrt(np.clip(img, 0.0, None))

        magnitude, angle = self.compute_gradients(img)
        cell_hists = self._build_cell_histograms(magnitude, angle)

        n_cells_y, n_cells_x, _ = cell_hists.shape
        by, bx = self.cells_per_block
        n_blocks_y = n_cells_y - by + 1
        n_blocks_x = n_cells_x - bx + 1

        blocks = []
        for y in range(n_blocks_y):
            for x in range(n_blocks_x):
                block = cell_hists[y:y + by, x:x + bx, :].ravel()
                blocks.append(self._l2_hys_normalize(block))

        return np.concatenate(blocks, axis=0)

    def extract_batch(self, images: np.ndarray) -> np.ndarray:
        """Extract HOG feature matrix (N, n_features) from a batch of images."""
        if images.ndim != 3:
            raise ValueError(f"Expected 3D batch (N, H, W), got shape {images.shape}")
        return np.vstack([self.extract(img) for img in images])


if __name__ == "__main__":
    from shape_dataset import generate_shape_dataset

    X_imgs, _, _ = generate_shape_dataset(n_samples_per_class=10, image_size=32, random_state=42)
    hog = HOGDescriptor(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    feat_vec = hog.extract(X_imgs[0])
    # For 32x32 image, 8x8 cell -> 4x4 cells -> 3x3 blocks of 2x2x9 = 324 features
    print(f"Input image shape : {X_imgs[0].shape}")
    print(f"HOG feature length: {len(feat_vec)} (expected: {3 * 3 * 4 * 9})")
    assert len(feat_vec) == 324
    print("HOG feature descriptor verification successful.")
