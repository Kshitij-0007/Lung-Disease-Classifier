"""
config.py
---------
Central configuration for the Lung Disease Classifier pipeline.
All hyper-parameters, paths, and constants are defined here so that
every other module can import from a single source of truth.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Force NVIDIA discrete GPU (usually index 0)
from pathlib import Path

import tensorflow as tf
# Prevent TensorFlow from grabbing all GPU memory (not needed for data loader)
try:
    tf.config.set_visible_devices([], 'GPU')
except Exception:
    pass

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
DATA_DIR       = BASE_DIR / "data"          # Root of the raw dataset
TRAIN_DIR      = DATA_DIR / "train"
VAL_DIR        = DATA_DIR / "val"
TEST_DIR       = DATA_DIR / "test"

ARTIFACTS_DIR  = BASE_DIR / "artifacts"
MODEL_DIR      = ARTIFACTS_DIR / "models"
LOG_DIR        = ARTIFACTS_DIR / "logs"
RESULTS_DIR    = ARTIFACTS_DIR / "results"

# Create directories if they don't exist
for _dir in [MODEL_DIR, LOG_DIR, RESULTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH  = str(MODEL_DIR / "best_model.keras")
FINAL_MODEL_PATH = str(MODEL_DIR / "final_model.keras")

# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
CLASS_NAMES = ["COVID-19", "Normal", "Other", "Pneumonia"]
NUM_CLASSES  = len(CLASS_NAMES)

# ─────────────────────────────────────────────
# Image settings
# ─────────────────────────────────────────────
IMG_SIZE    = (224, 224)   # EfficientNetB0 native resolution
IMG_SHAPE   = IMG_SIZE + (3,)
CHANNELS    = 3

# ─────────────────────────────────────────────
# Training hyper-parameters
# ─────────────────────────────────────────────
BATCH_SIZE        = 128   # Optimized for RTX 4050 (6GB VRAM) + Mixed Precision
USE_MIXED_PRECISION = True
SEED              = 42

# Phase 1 – frozen backbone
PHASE1_EPOCHS     = 20
PHASE1_LR         = 1e-3

# Phase 2 – fine-tuning (unfreeze top layers)
PHASE2_EPOCHS     = 30
PHASE2_LR         = 1e-5
FINE_TUNE_AT      = 100   # Unfreeze from this layer index onwards

# Label smoothing
LABEL_SMOOTHING   = 0.1

# ─────────────────────────────────────────────
# Performance Optimization (Torch Backend)
# ─────────────────────────────────────────────
TORCH_CUDNN_BENCHMARK = True
TORCH_MATMUL_PRECISION = "high"

# ─────────────────────────────────────────────
# Regularisation
# ─────────────────────────────────────────────
DROPOUT_RATE      = 0.4
L2_FACTOR         = 1e-4

# ─────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────
ROTATION_FACTOR       = 0.10   # ±10 %
TRANSLATION_FACTOR    = 0.10
ZOOM_FACTOR           = 0.10
CONTRAST_FACTOR       = 0.10
BRIGHTNESS_FACTOR     = 0.10
HORIZONTAL_FLIP       = True

# ─────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────
EARLY_STOPPING_PATIENCE   = 7
REDUCE_LR_PATIENCE        = 3
REDUCE_LR_FACTOR          = 0.3
REDUCE_LR_MIN_LR          = 1e-8

# ─────────────────────────────────────────────
# Health-score weights (predict.py)
# ─────────────────────────────────────────────
# Each disease class has a severity penalty [0, 1].
# Normal class contributes positively.
HEALTH_SCORE_WEIGHTS = {
    "COVID-19":    0.90,
    "Normal":      0.00,   # handled separately as the "good" class
    "Other":       0.50,
    "Pneumonia":   0.70,
}
HEALTH_SCORE_BASE = 100.0

# ─────────────────────────────────────────────
# Misc
# ─────────────────────────────────────────────
VERBOSITY = 1
