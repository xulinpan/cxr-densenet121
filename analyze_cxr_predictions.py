from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    y_true: list[int] = []
    y_prob: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_true.append(int(row["true_label"]))
            y_prob.append(float(row["p_pneumonia"]))
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_prob, dtype=np.float32)


def point_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "sensitivity_recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": recall_score(1 - y_true, 1 - y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    keys = ["accuracy", "precision", "sensitivity_recall", "specificity", "f1", "auroc", "auprc"]
    values = {key: [] for key in keys}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        metrics = point_metrics(yt, yp, threshold)
        for key in keys:
            values[key].append(metrics[key])

    return {
        key: {
            "mean": float(np.mean(vals)),
            "ci95_low": float(np.percentile(vals, 2.5)),
            "ci95_high": float(np.percentile(vals, 97.5)),
        }
        for key, vals in values.items()
        if vals
    }


def plot_curves(y_true: np.ndarray, y_prob: np.ndarray, output_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AUPRC = {auprc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CXR DenseNet prediction CSV with journal-style metrics.")
    parser.add_argument("--predictions", type=Path, default=Path("models_cxr_densenet121/test_predictions.csv"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("models_cxr_densenet121/analysis"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_prob = read_predictions(args.predictions)
    metrics = point_metrics(y_true, y_prob, args.threshold)
    ci = bootstrap_ci(y_true, y_prob, args.threshold, args.n_bootstrap, args.seed)
    plot_curves(y_true, y_prob, args.output_dir)

    report = {
        "threshold": args.threshold,
        "n": int(len(y_true)),
        "point_metrics": metrics,
        "bootstrap_95ci": ci,
    }
    report_path = args.output_dir / "journal_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["point_metrics"], indent=2))
    print(f"Saved analysis: {report_path}")
    print(f"Saved ROC curve: {args.output_dir / 'roc_curve.png'}")
    print(f"Saved PR curve: {args.output_dir / 'precision_recall_curve.png'}")


if __name__ == "__main__":
    main()
