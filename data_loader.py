"""
data_loader.py
--------------
tf.data pipeline with:
  * Grayscale -> RGB conversion
  * EfficientNetB0 preprocessing
  * On-the-fly augmentation (train split only)
  * Class-weight computation for imbalanced datasets
"""

import os
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import tensorflow as tf
import keras
from sklearn.utils.class_weight import compute_class_weight

import config
import kagglehub

# Download dataset (auto-cached)
path = kagglehub.dataset_download(
    "tawsifurrahman/covid19-radiography-database"
)

print("Dataset path:", path)

# -------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------

def _parse_image(file_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Read an image file from disk, decode it, convert to RGB if needed,
    resize, and apply EfficientNet preprocessing ([0, 255] -> model-ready).
    """
    raw   = tf.io.read_file(file_path)
    image = tf.image.decode_image(raw, channels=config.CHANNELS, expand_animations=False)
    image.set_shape([None, None, config.CHANNELS])

    image = tf.image.resize(image, config.IMG_SIZE)
    image = tf.cast(image, tf.float32)

    # EfficientNetB0 expects pixel values in [0, 255]; its internal
    # preprocessing layer handles normalisation.
    return image, label


# -------------------------------------------------------------
# File-path & label discovery
# -------------------------------------------------------------

def _collect_file_paths(root: Path) -> Tuple[List[str], List[int]]:
    """
    Walk *root* expecting the ImageFolder layout:
        root/
          <class_name>/
            image1.jpg
            ...

    Only classes listed in config.CLASS_NAMES are included.
    Returns (file_paths, integer_labels).
    """
    class_to_idx = {cls: i for i, cls in enumerate(config.CLASS_NAMES)}
    file_paths: List[str] = []
    labels: List[int]     = []

    for cls_name in config.CLASS_NAMES:
        cls_dir = root / cls_name
        if not cls_dir.exists():
            print(f"  [WARNING] Class directory not found: {cls_dir}")
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"):
            for img_path in cls_dir.glob(ext):
                file_paths.append(str(img_path))
                labels.append(class_to_idx[cls_name])

    if not file_paths:
        raise FileNotFoundError(
            f"No images found under '{root}'. "
            "Please check that DATA_DIR is set correctly in config.py."
        )

    return file_paths, labels


# -------------------------------------------------------------
# Public API
# -------------------------------------------------------------

def build_dataset(
    root: Path,
    split: str,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """
    Build a batched, prefetched tf.data.Dataset.

    Parameters
    ----------
    root      : Directory containing per-class sub-folders.
    split     : One of {"train", "val", "test"} – controls augmentation.
    batch_size: Mini-batch size.
    shuffle   : Whether to shuffle file order before batching.

    Returns
    -------
    tf.data.Dataset yielding (image_batch, label_batch) tuples where
    image_batch has shape (B, H, W, 3) and label_batch is integer-encoded.
    """
    file_paths, labels = _collect_file_paths(root)

    print(
        f"  [{split.upper()}] Found {len(file_paths)} images across "
        f"{len(set(labels))} classes."
    )

    ds = tf.data.Dataset.from_tensor_slices(
        (tf.constant(file_paths), tf.constant(labels, dtype=tf.int32))
    )

    if shuffle:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=config.SEED, reshuffle_each_iteration=True)

    # Decode + resize
    ds = ds.map(_parse_image, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)

    # Cache the processed images in RAM to avoid redundant disk I/O
    ds = ds.cache()

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def compute_class_weights(root: Path) -> Dict[int, float]:
    """
    Compute sklearn-style balanced class weights from the training directory.

    Returns
    -------
    dict mapping integer class index -> float weight.
    """
    _, labels = _collect_file_paths(root)
    unique_classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=labels
    )
    class_weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}

    print("\n  Class weights:")
    for idx, w in class_weight_dict.items():
        print(f"    {config.CLASS_NAMES[idx]:<15} -> {w:.4f}")

    return class_weight_dict


def get_datasets(
    batch_size: int = config.BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Convenience wrapper that returns (train_ds, val_ds, test_ds).
    """
    print("\n[DataLoader] Building datasets ...")
    train_ds = build_dataset(config.TRAIN_DIR, split="train", batch_size=batch_size, shuffle=True)
    val_ds   = build_dataset(config.VAL_DIR,   split="val",   batch_size=batch_size, shuffle=False)
    test_ds  = build_dataset(config.TEST_DIR,  split="test",  batch_size=batch_size, shuffle=False)
    return train_ds, val_ds, test_ds
