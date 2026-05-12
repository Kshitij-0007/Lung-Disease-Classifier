"""
predict.py
----------
Inference utilities for single images or batches:
  • Return per-class probability vector
  • Return top-3 predicted classes with probabilities
  • Compute a composite "health score" (0–100) based on the
    Normal-class probability and disease-severity penalties

Health Score Formula
--------------------
    health_score = base_score * P(Normal)
                   - Σ  (penalty_i * P(class_i))   for disease classes i

Clamped to [0, 100].
"""

from pathlib import Path
from typing import Union, List, Dict, Any

import numpy as np
import tensorflow as tf
import keras

import config


# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────

def _load_and_preprocess(image_path: Union[str, Path]) -> tf.Tensor:
    """
    Load a single image from disk, convert to RGB if grayscale,
    resize to model input size, and return a (1, H, W, 3) tensor.
    """
    raw   = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(raw, channels=config.CHANNELS, expand_animations=False)
    image.set_shape([None, None, config.CHANNELS])

    image = tf.image.resize(image, config.IMG_SIZE)
    image = tf.cast(image, tf.float32)
    image = tf.expand_dims(image, axis=0)   # Add batch dimension
    return image


def _compute_health_score(probs: np.ndarray) -> float:
    """
    Compute a health score from class probabilities.

    Parameters
    ----------
    probs : 1-D array of shape (NUM_CLASSES,) with class probabilities.

    Returns
    -------
    Float in [0, 100].
    """
    normal_idx  = config.CLASS_NAMES.index("Normal")
    normal_prob = float(probs[normal_idx])

    # Base contribution from being Normal
    score = config.HEALTH_SCORE_BASE * normal_prob

    # Subtract disease penalties
    for cls_name, penalty in config.HEALTH_SCORE_WEIGHTS.items():
        if cls_name == "Normal":
            continue
        cls_idx = config.CLASS_NAMES.index(cls_name)
        score  -= penalty * config.HEALTH_SCORE_BASE * float(probs[cls_idx])

    return float(np.clip(score, 0.0, config.HEALTH_SCORE_BASE))


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def predict_image(
    model: keras.Model,
    image_path: Union[str, Path],
) -> Dict[str, Any]:
    """
    Run inference on a single chest X-ray image.

    Parameters
    ----------
    model      : Loaded Keras model.
    image_path : Path to the image file.

    Returns
    -------
    dict with keys:
        probabilities  – {class_name: probability} for all classes
        top3           – list of (class_name, probability) for top-3
        predicted_class – most probable class name
        confidence     – probability of the predicted class
        health_score   – composite health score [0, 100]
    """
    image    = _load_and_preprocess(image_path)
    probs_np = model.predict(image, verbose=0)[0]   # shape (NUM_CLASSES,)

    return _format_result(probs_np)


def predict_batch(
    model: keras.Model,
    image_paths: List[Union[str, Path]],
    batch_size: int = config.BATCH_SIZE,
) -> List[Dict[str, Any]]:
    """
    Run inference on a list of image paths.

    Parameters
    ----------
    model       : Loaded Keras model.
    image_paths : List of paths to image files.
    batch_size  : Number of images to process at once.

    Returns
    -------
    List of result dicts (one per image, same schema as predict_image).
    """
    results = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        batch_imgs  = tf.concat(
            [_load_and_preprocess(p) for p in batch_paths], axis=0
        )
        batch_probs = model.predict(batch_imgs, verbose=0)   # (B, C)

        for probs_np in batch_probs:
            results.append(_format_result(probs_np))

    return results


def _format_result(probs_np: np.ndarray) -> Dict[str, Any]:
    """Build the standardised prediction result dict from a probability array."""
    # All probabilities
    prob_dict = {
        cls: round(float(p), 6)
        for cls, p in zip(config.CLASS_NAMES, probs_np)
    }

    # Top-3
    top3_indices = np.argsort(probs_np)[::-1][:3]
    top3 = [
        {"class": config.CLASS_NAMES[i], "probability": round(float(probs_np[i]), 6)}
        for i in top3_indices
    ]

    # Best prediction
    best_idx = int(np.argmax(probs_np))

    # Health score
    health_score = _compute_health_score(probs_np)

    return {
        "probabilities"   : prob_dict,
        "top3"            : top3,
        "predicted_class" : config.CLASS_NAMES[best_idx],
        "confidence"      : round(float(probs_np[best_idx]), 6),
        "health_score"    : round(health_score, 2),
    }


def load_model(checkpoint_path: str = config.BEST_MODEL_PATH) -> keras.Model:
    """Convenience function to load a saved model for prediction."""
    print(f"[Predict] Loading model from {checkpoint_path} …")
    return keras.models.load_model(checkpoint_path)
