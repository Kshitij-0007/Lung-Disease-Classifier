"""
train.py
--------
Orchestrates two-phase training with:
  * EarlyStopping
  * ReduceLROnPlateau
  * ModelCheckpoint (saves best val_accuracy model)
  * TensorBoard logging
  * Class-weight injection
"""

import json
from datetime import datetime
from pathlib import Path

import tensorflow as tf
import keras

import config
from data_loader import get_datasets, compute_class_weights
from model import get_phase1_model, prepare_phase2

# -- Global performance setup ---------------------------------
if config.USE_MIXED_PRECISION:
    try:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("[Performance] Mixed precision (float16) enabled.")
    except Exception as e:
        print(f"[Performance] Failed to set mixed precision: {e}")

def _verify_gpu():
    """Diagnostic to ensure Torch/Keras is seeing the GPU and applying optimisations."""
    import torch
    backend = keras.backend.backend()
    print(f"\n[Performance] Keras backend: {backend}")
    
    if backend == "torch":
        # -- Apply Advanced Optimizations -----------------------
        if config.TORCH_CUDNN_BENCHMARK:
            torch.backends.cudnn.benchmark = True
            print("[Performance] CuDNN Benchmark: ENABLED")
        
        torch.set_float32_matmul_precision(config.TORCH_MATMUL_PRECISION)
        print(f"[Performance] Matmul Precision: {config.TORCH_MATMUL_PRECISION}")

        count = torch.cuda.device_count()
        print(f"[Performance] CUDA devices found: {count}")
        print(f"[Performance] Torch CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[Performance] Active GPU: {device_name} ({vram_total:.1f} GB VRAM)")
            
            # Force a small tensor operation to trigger GPU initialization
            _ = torch.tensor([1.0], device="cuda")
            print("[Performance] GPU initialization successful.")
    print("-" * 50)


# -------------------------------------------------------------
# Callback factory
# -------------------------------------------------------------

def _make_callbacks(phase: int) -> list:
    """
    Construct the callback stack for the given training phase.

    Parameters
    ----------
    phase : 1 or 2 - used to namespace TensorBoard logs.
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tb_log    = str(config.LOG_DIR / f"phase{phase}_{timestamp}")

    callbacks = [
        # -- 1. TensorBoard -------------------------------------
        keras.callbacks.TensorBoard(
            log_dir=tb_log,
            histogram_freq=1,
            write_graph=False,
            update_freq="epoch",
        ),
        # -- 2. Best-model checkpoint ---------------------------
        keras.callbacks.ModelCheckpoint(
            filepath=config.BEST_MODEL_PATH,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        # -- 3. Early stopping ----------------------------------
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        # -- 4. Reduce LR on plateau ----------------------------
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.REDUCE_LR_MIN_LR,
            verbose=1,
        ),
        # -- 5. CSV logger --------------------------------------
        keras.callbacks.CSVLogger(
            filename=str(config.RESULTS_DIR / f"training_log_phase{phase}.csv"),
            append=False,
        ),
    ]
    print(f"  TensorBoard logs -> {tb_log}")
    return callbacks


# -------------------------------------------------------------
# Label encoding helper for CategoricalCrossentropy
# -------------------------------------------------------------

def _one_hot_map(ds: tf.data.Dataset, num_classes: int = config.NUM_CLASSES) -> tf.data.Dataset:
    """Convert integer label batches to one-hot vectors."""
    return ds.map(
        lambda x, y: (x, tf.one_hot(y, depth=num_classes)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )


# -------------------------------------------------------------
# Public entry-point
# -------------------------------------------------------------

def run_training(batch_size: int = config.BATCH_SIZE) -> keras.Model:
    """
    Execute the full two-phase training loop.

    Phase 1: Train classification head with frozen EfficientNetB0 backbone.
    Phase 2: Fine-tune top backbone layers with a much smaller learning rate.

    Returns
    -------
    The trained Keras model (best weights restored by EarlyStopping).
    """
    _verify_gpu()

    # -- Data ---------------------------------------------------
    train_ds, val_ds, _ = get_datasets(batch_size=batch_size)

    # One-hot encode labels for CategoricalCrossentropy
    train_ds_ohe = _one_hot_map(train_ds)
    val_ds_ohe   = _one_hot_map(val_ds)

    # Class weights for imbalanced dataset
    class_weights = compute_class_weights(config.TRAIN_DIR)
    _save_class_weights(class_weights)

    # -- Model --------------------------------------------------
    model = get_phase1_model()

    # ==========================================
    # Phase 1 - train head only
    # ==========================================
    print(f"\n{'='*55}")
    print(f"  PHASE 1 - Head training  ({config.PHASE1_EPOCHS} epochs max)")
    print(f"{'='*55}")

    history_p1 = model.fit(
        train_ds_ohe,
        validation_data=val_ds_ohe,
        epochs=config.PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=_make_callbacks(phase=1),
        verbose=config.VERBOSITY,
    )
    _save_history(history_p1, phase=1)

    # ==========================================
    # Phase 2 - fine-tune
    # ==========================================
    print(f"\n{'='*55}")
    print(f"  PHASE 2 - Fine-tuning    ({config.PHASE2_EPOCHS} epochs max)")
    print(f"{'='*55}")

    prepare_phase2(model)

    history_p2 = model.fit(
        train_ds_ohe,
        validation_data=val_ds_ohe,
        epochs=config.PHASE2_EPOCHS,
        class_weight=class_weights,
        callbacks=_make_callbacks(phase=2),
        verbose=config.VERBOSITY,
    )
    _save_history(history_p2, phase=2)

    # -- Persist final model ------------------------------------
    model.save(config.FINAL_MODEL_PATH)
    print(f"\n[Train] Final model saved -> {config.FINAL_MODEL_PATH}")

    return model


# -------------------------------------------------------------
# Persistence helpers
# -------------------------------------------------------------

def _save_history(history: keras.callbacks.History, phase: int) -> None:
    """Serialise Keras History to JSON for later plotting."""
    out = config.RESULTS_DIR / f"history_phase{phase}.json"
    with open(out, "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f,
            indent=2,
        )
    print(f"  History saved -> {out}")


def _save_class_weights(cw: dict) -> None:
    out = config.RESULTS_DIR / "class_weights.json"
    with open(out, "w") as f:
        json.dump({config.CLASS_NAMES[k]: v for k, v in cw.items()}, f, indent=2)
    print(f"  Class weights saved -> {out}")
