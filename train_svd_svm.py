from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_image_paths(split_dir: Path) -> Iterable[tuple[Path, int]]:
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path, label


def load_image(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("L")
        img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr.reshape(-1)


def load_split(split_dir: Path, image_size: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    paths: list[str] = []

    for path, label in iter_image_paths(split_dir):
        try:
            x_rows.append(load_image(path, image_size))
            y_rows.append(label)
            paths.append(str(path))
        except Exception as exc:
            print(f"Skipping unreadable image: {path} ({exc})")

    if not x_rows:
        raise ValueError(f"No readable images found in {split_dir}")

    return np.vstack(x_rows), np.asarray(y_rows, dtype=np.int64), paths


def make_model(n_components: int, kernel: str, c_value: float, gamma: str | float) -> Pipeline:
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
            (
                "svm",
                SVC(
                    kernel=kernel,
                    C=c_value,
                    gamma=gamma,
                    class_weight="balanced",
                    probability=True,
                    random_state=42,
                ),
            ),
        ]
    )


def parse_gamma(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    return float(value)


def evaluate(model: Pipeline, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(x_test)
    y_score = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True,
        ),
    }
    return metrics


def print_metrics(metrics: dict) -> None:
    print("\nTest metrics")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 score : {metrics['f1']:.4f}")
    print(f"ROC AUC  : {metrics['roc_auc']:.4f}")
    print("\nConfusion matrix")
    print("Rows=true label, columns=predicted label")
    print(f"             pred NORMAL  pred PNEUMONIA")
    print(f"true NORMAL  {metrics['confusion_matrix'][0][0]:11d}  {metrics['confusion_matrix'][0][1]:14d}")
    print(f"true PNEUM.  {metrics['confusion_matrix'][1][0]:11d}  {metrics['confusion_matrix'][1][1]:14d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an SVD + SVM classifier for NORMAL vs PNEUMONIA chest X-rays."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Dataset root containing train/ and test/.")
    parser.add_argument("--image-size", type=int, default=64, help="Resize images to image-size x image-size.")
    parser.add_argument("--svd-components", type=int, default=120, help="Number of SVD components.")
    parser.add_argument("--kernel", choices=["linear", "rbf", "poly", "sigmoid"], default="rbf", help="SVM kernel.")
    parser.add_argument("--c-value", type=float, default=10.0, help="SVM C value.")
    parser.add_argument("--gamma", type=parse_gamma, default="scale", help="SVM gamma: scale, auto, or a float.")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Directory for model outputs.")
    args = parser.parse_args()

    train_dir = args.data_dir / "train"
    test_dir = args.data_dir / "test"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("Expected dataset folders named train/ and test/.")

    print("Loading training images...")
    x_train, y_train, _ = load_split(train_dir, args.image_size)
    print(f"Training shape: {x_train.shape}; class counts: {np.bincount(y_train).tolist()}")

    print("Loading test images...")
    x_test, y_test, _ = load_split(test_dir, args.image_size)
    print(f"Test shape: {x_test.shape}; class counts: {np.bincount(y_test).tolist()}")

    max_components = min(x_train.shape[0] - 1, x_train.shape[1] - 1)
    if args.svd_components > max_components:
        raise ValueError(f"--svd-components must be <= {max_components} for this dataset/image size.")

    model = make_model(args.svd_components, args.kernel, args.c_value, args.gamma)

    print("\nTraining SVD + SVM model...")
    model.fit(x_train, y_train)

    svd = model.named_steps["svd"]
    explained_variance = float(np.sum(svd.explained_variance_ratio_))
    print(f"SVD explained variance ratio sum: {explained_variance:.4f}")

    metrics = evaluate(model, x_test, y_test)
    print_metrics(metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "svd_svm_chest_xray.joblib"
    metrics_path = args.output_dir / "svd_svm_metrics.json"

    joblib.dump(
        {
            "model": model,
            "class_names": CLASS_NAMES,
            "image_size": args.image_size,
            "svd_components": args.svd_components,
            "kernel": args.kernel,
            "c_value": args.c_value,
            "gamma": args.gamma,
        },
        model_path,
    )

    metrics["svd_explained_variance_ratio_sum"] = explained_variance
    metrics["train_class_counts"] = dict(zip(CLASS_NAMES, np.bincount(y_train).astype(int).tolist()))
    metrics["test_class_counts"] = dict(zip(CLASS_NAMES, np.bincount(y_test).astype(int).tolist()))
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
