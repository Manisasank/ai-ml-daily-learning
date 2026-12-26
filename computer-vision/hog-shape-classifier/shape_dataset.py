"""
Synthetic Geometric Shape Image Dataset Generator
Generates 32x32 grayscale images across 4 distinct classes (Circle, Square,
Triangle, Diagonal Cross) with random spatial shifts, brightness offsets,
contrast scaling, and Gaussian sensor noise.
"""

from typing import List, Tuple
import numpy as np


CLASS_NAMES = ["circle", "square", "triangle", "cross"]


def _render_shape(
    shape_idx: int,
    size: int,
    dx: int,
    dy: int,
    radius: float,
    contrast: float,
    bg_level: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Render a single shifted, contrast-varied 2D geometric shape."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    cx = (size / 2.0) + dx
    cy = (size / 2.0) + dy

    mask = np.zeros((size, size), dtype=bool)

    if shape_idx == 0:  # Circle
        mask = ((x_grid - cx) ** 2 + (y_grid - cy) ** 2) <= radius ** 2
    elif shape_idx == 1:  # Square
        mask = (np.abs(x_grid - cx) <= radius * 0.9) & (np.abs(y_grid - cy) <= radius * 0.9)
    elif shape_idx == 2:  # Upright Triangle
        rel_y = y_grid - (cy - radius)
        height = 2.0 * radius
        in_vertical = (rel_y >= 0.0) & (rel_y <= height)
        half_width = (rel_y / max(height, 1e-6)) * (radius * 1.05)
        mask = in_vertical & (np.abs(x_grid - cx) <= half_width)
    elif shape_idx == 3:  # Diagonal Cross (X)
        u = (x_grid - cx) + (y_grid - cy)
        v = (x_grid - cx) - (y_grid - cy)
        arm = radius * 1.1
        thickness = max(1.8, radius * 0.28)
        in_box = (np.abs(x_grid - cx) <= arm) & (np.abs(y_grid - cy) <= arm)
        mask = in_box & ((np.abs(u) <= thickness) | (np.abs(v) <= thickness))
    else:
        raise ValueError(f"Unsupported shape_idx: {shape_idx}")

    img = np.full((size, size), bg_level, dtype=np.float64)
    img[mask] = bg_level + contrast
    noise = rng.normal(0.0, 6.0, size=(size, size))
    return np.clip(img + noise, 0.0, 255.0)


def generate_shape_dataset(
    n_samples_per_class: int = 150,
    image_size: int = 32,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Generate balanced synthetic dataset of shifted geometric shapes.

    Returns:
        images: Array of shape (N, image_size, image_size) in [0, 255].
        labels: Integer class array of shape (N,).
        class_names: Ordered class names.
    """
    if n_samples_per_class < 10:
        raise ValueError(f"n_samples_per_class must be >= 10, got {n_samples_per_class}")
    if image_size < 16:
        raise ValueError(f"image_size must be >= 16, got {image_size}")

    rng = np.random.RandomState(random_state)
    images: List[np.ndarray] = []
    labels: List[int] = []

    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(n_samples_per_class):
            dx = int(rng.randint(-4, 5))
            dy = int(rng.randint(-4, 5))
            radius = float(rng.uniform(image_size * 0.24, image_size * 0.31))
            bg_level = float(rng.uniform(15.0, 85.0))
            contrast = float(rng.uniform(90.0, 160.0))

            img = _render_shape(cls_idx, image_size, dx, dy, radius, contrast, bg_level, rng)
            images.append(img)
            labels.append(cls_idx)

    X = np.stack(images, axis=0)
    y = np.array(labels, dtype=np.int64)

    perm = rng.permutation(len(y))
    return X[perm], y[perm], list(CLASS_NAMES)


if __name__ == "__main__":
    X_imgs, y_lbls, names = generate_shape_dataset(n_samples_per_class=100, image_size=32)
    counts = np.bincount(y_lbls)
    print(f"Generated shape dataset: {X_imgs.shape} | Classes: {names}")
    print(f"Samples per class      : {dict(zip(names, counts.tolist()))}")
    print(f"Pixel intensity range  : [{X_imgs.min():.1f}, {X_imgs.max():.1f}]")
