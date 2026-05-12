"""
main.py
-------
Unified entry-point for the Lung Disease Classifier pipeline.

Usage examples
--------------
# Train from scratch
python main.py --mode train

# Evaluate the best checkpoint on the test set
python main.py --mode evaluate

# Predict a single image
python main.py --mode predict --image path/to/xray.png

# Predict a batch (images in a folder)
python main.py --mode predict --image path/to/folder/

# Full pipeline: train + evaluate
python main.py --mode all
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
import argparse
import json
import sys
from pathlib import Path

import config  # noqa: F401   (imports must succeed before TF loads)


def _train() -> None:
    from train import run_training
    print("\n" + "=" * 60)
    print("  LUNG DISEASE CLASSIFIER  |  Training Mode")
    print("=" * 60)
    run_training()


def _evaluate(checkpoint: str) -> None:
    import keras
    from evaluate import evaluate

    print("\n" + "=" * 60)
    print("  LUNG DISEASE CLASSIFIER  |  Evaluation Mode")
    print("=" * 60)

    model = keras.models.load_model(checkpoint)
    results = evaluate(model)

    print("\n[Main] Final evaluation summary:")
    print(f"  Accuracy   : {results['accuracy'] * 100:.2f} %")
    print(f"  Macro AUC  : {results['roc_auc'].get('macro', 'N/A')}")


def _predict(image_arg: str, checkpoint: str) -> None:
    import keras
    from predict import predict_image, predict_batch, load_model

    print("\n" + "=" * 60)
    print("  LUNG DISEASE CLASSIFIER  |  Prediction Mode")
    print("=" * 60)

    model  = load_model(checkpoint)
    target = Path(image_arg)

    if target.is_file():
        result = predict_image(model, target)
        _print_result(str(target), result)

    elif target.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        image_paths = sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        if not image_paths:
            print(f"  [ERROR] No image files found in: {target}")
            sys.exit(1)

        results = predict_batch(model, image_paths)
        for path, result in zip(image_paths, results):
            _print_result(str(path), result)

    else:
        print(f"  [ERROR] '{image_arg}' is neither a valid file nor a directory.")
        sys.exit(1)


def _print_result(image_path: str, result: dict) -> None:
    """Pretty-print a single prediction result to stdout."""
    print(f"\n  Image        : {image_path}")
    print(f"  Prediction   : {result['predicted_class']}  "
          f"(confidence: {result['confidence'] * 100:.1f} %)")
    print(f"  Health Score : {result['health_score']:.1f} / 100")
    print("  Top-3 predictions:")
    for rank, entry in enumerate(result["top3"], start=1):
        print(f"    {rank}. {entry['class']:<15} {entry['probability'] * 100:.2f} %")
    print("  Full probability distribution:")
    for cls, prob in result["probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"    {cls:<15} {prob * 100:5.2f} %  {bar}")


# -------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lung Disease Classifier - Multi-class Chest X-Ray Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "predict", "all"],
        default="all",
        help=(
            "Pipeline mode:\n"
            "  train    - Train the model (two-phase)\n"
            "  evaluate - Evaluate best checkpoint on test set\n"
            "  predict  - Predict from --image path\n"
            "  all      - Train then evaluate\n"
        ),
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an image file or folder (required for --mode predict).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=config.BEST_MODEL_PATH,
        help=f"Model checkpoint to load. Default: {config.BEST_MODEL_PATH}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Batch size for training / inference. Default: {config.BATCH_SIZE}",
    )
    return parser.parse_args()


# -------------------------------------------------------------
# Entry-point
# -------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.mode == "train":
        _train()

    elif args.mode == "evaluate":
        _evaluate(args.checkpoint)

    elif args.mode == "predict":
        if not args.image:
            print("  [ERROR] --image is required for --mode predict.")
            sys.exit(1)
        _predict(args.image, args.checkpoint)

    elif args.mode == "all":
        _train()
        _evaluate(args.checkpoint)


if __name__ == "__main__":
    main()
