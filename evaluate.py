"""
evaluate.py
-----------
Comprehensive evaluation on the held-out test set:
  * Overall accuracy & loss
  * Per-class classification report (precision / recall / F1)
  * Confusion matrix (saved as PNG)
  * Per-class ROC-AUC and macro-averaged AUC
All artefacts are saved to config.RESULTS_DIR.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # Headless rendering
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc as sklearn_auc,
)

import tensorflow as tf
import keras

import config
from data_loader import build_dataset


# -------------------------------------------------------------
# Main evaluation function
# -------------------------------------------------------------

def evaluate(model: keras.Model, save_dir: Path = config.RESULTS_DIR) -> dict:
    """
    Run inference on the test set and produce all evaluation artefacts.

    Parameters
    ----------
    model    : Trained Keras model.
    save_dir : Directory where reports and plots are written.

    Returns
    -------
    dict with keys: accuracy, loss, per_class_report, roc_auc.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Evaluate] Running inference on test set ...")
    test_ds = build_dataset(config.TEST_DIR, split="test", shuffle=False)

    # -- Collect predictions & ground-truth -------------------
    all_probs  = []   # shape (N, C)
    all_labels = []   # integer labels

    for images, labels in test_ds:
        probs = model.predict_on_batch(images)
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)    # (N, C)
    all_labels = np.concatenate(all_labels, axis=0)     # (N,)
    all_preds  = np.argmax(all_probs, axis=1)

    # One-hot for AUC
    n_classes  = config.NUM_CLASSES
    labels_ohe = np.eye(n_classes)[all_labels]

    # -- Scalar metrics ----------------------------------------
    accuracy = float(np.mean(all_preds == all_labels))
    print(f"\n  Test Accuracy : {accuracy * 100:.2f} %")

    # -- Classification report ---------------------------------
    report_str = classification_report(
        all_labels,
        all_preds,
        target_names=config.CLASS_NAMES,
        zero_division=0,
    )
    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=config.CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print("\n  Classification Report:\n")
    print(report_str)

    report_path = save_dir / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write(report_str)
    print(f"  Report saved -> {report_path}")

    # -- Confusion matrix --------------------------------------
    cm = confusion_matrix(all_labels, all_preds)
    _plot_confusion_matrix(cm, save_dir)

    # -- ROC-AUC (per class + macro) ---------------------------
    roc_results = _compute_roc(all_labels, all_probs, labels_ohe, save_dir)

    # -- Persist summary ----------------------------------------
    summary = {
        "accuracy"          : round(accuracy, 4),
        "per_class_report"  : report_dict,
        "roc_auc"           : roc_results,
    }
    summary_path = save_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Evaluation summary saved -> {summary_path}")

    return summary


# -------------------------------------------------------------
# Plotting helpers
# -------------------------------------------------------------

def _plot_confusion_matrix(cm: np.ndarray, save_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out = save_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved -> {out}")


def _compute_roc(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    y_true_ohe: np.ndarray,
    save_dir: Path,
) -> dict:
    """Compute OvR ROC-AUC for each class and macro average. Save ROC curve plot."""
    per_class_auc: dict = {}

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, config.NUM_CLASSES))

    for i, (cls_name, color) in enumerate(zip(config.CLASS_NAMES, colors)):
        if len(np.unique(y_true_ohe[:, i])) < 2:
            print(f"  [WARNING] Class '{cls_name}' has only one label in test set – AUC skipped.")
            per_class_auc[cls_name] = None
            continue

        fpr, tpr, _ = roc_curve(y_true_ohe[:, i], y_probs[:, i])
        roc_auc_val = sklearn_auc(fpr, tpr)
        per_class_auc[cls_name] = round(float(roc_auc_val), 4)

        ax.plot(
            fpr, tpr,
            color=color,
            lw=2,
            label=f"{cls_name} (AUC = {roc_auc_val:.3f})",
        )

    # Macro AUC
    valid_labels = [i for i in range(config.NUM_CLASSES)
                    if len(np.unique(y_true_ohe[:, i])) > 1]
    if valid_labels:
        macro_auc = roc_auc_score(
            y_true_ohe[:, valid_labels],
            y_probs[:, valid_labels],
            average="macro",
            multi_class="ovr",
        )
        per_class_auc["macro"] = round(float(macro_auc), 4)
        print(f"\n  Macro ROC-AUC : {macro_auc:.4f}")
    else:
        per_class_auc["macro"] = None

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out = save_dir / "roc_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  ROC curves saved -> {out}")

    return per_class_auc


# -------------------------------------------------------------
# Stand-alone usage
# -------------------------------------------------------------

def evaluate_from_checkpoint(checkpoint_path: str = config.BEST_MODEL_PATH) -> dict:
    """Load a saved model and run full evaluation."""
    print(f"\n[Evaluate] Loading model from {checkpoint_path} ...")
    model = keras.models.load_model(checkpoint_path)
    return evaluate(model)
