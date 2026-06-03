from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def specificity_from_confusion(cm: list[list[int]]) -> float:
    tn, fp = cm[0]
    return tn / max(1, tn + fp)


def load_svd_svm(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cm = data["confusion_matrix"]
    return {
        "model": "SVD-SVM",
        "accuracy": data["accuracy"],
        "precision": data["precision"],
        "sensitivity_recall": data["recall"],
        "specificity": specificity_from_confusion(cm),
        "f1": data["f1"],
        "auroc": data["roc_auc"],
        "auprc": None,
        "confusion_matrix": cm,
    }


def load_deep_model(name: str, path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    test = data["test"]
    return {
        "model": name,
        "accuracy": test["accuracy"],
        "precision": test["precision"],
        "sensitivity_recall": test["recall_sensitivity"],
        "specificity": test["specificity"],
        "f1": test["f1"],
        "auroc": test["auroc"],
        "auprc": test.get("auprc"),
        "confusion_matrix": test["confusion_matrix"],
    }


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = ["model", "accuracy", "precision", "sensitivity_recall", "specificity", "f1", "auroc", "auprc", "confusion_matrix"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    fields = ["model", "accuracy", "precision", "sensitivity_recall", "specificity", "f1", "auroc", "auprc", "confusion_matrix"]
    labels = ["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUROC", "AUPRC", "Confusion matrix"]
    lines = [
        "# Model Comparison",
        "",
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(labels)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row[field]) for field in fields) + " |")
    lines.append("")
    lines.append("Confusion matrix format is `[[TN, FP], [FN, TP]]`.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a comparison table across saved model metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("model_comparison"))
    args = parser.parse_args()

    candidates = [
        ("SVD-SVM", Path("models/svd_svm_metrics.json"), load_svd_svm),
        ("CXR-pretrained DenseNet-121", Path("models_cxr_densenet121/metrics.json"), None),
        ("ImageNet ResNet-50", Path("models_resnet50_imagenet/metrics.json"), None),
        ("ImageNet EfficientNet-B0", Path("models_efficientnet_b0_imagenet/metrics.json"), None),
        ("ImageNet DenseNet-121", Path("models_densenet121_imagenet_imagenet/metrics.json"), None),
    ]

    rows: list[dict[str, Any]] = []
    for name, path, loader in candidates:
        if not path.exists():
            continue
        if loader is not None:
            rows.append(loader(path))
        else:
            rows.append(load_deep_model(name, path))

    if not rows:
        raise FileNotFoundError("No saved metrics files found.")

    rows.sort(key=lambda row: (row["auroc"] or 0.0), reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "model_comparison.csv")
    write_markdown(rows, args.output_dir / "model_comparison.md")
    print((args.output_dir / "model_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
