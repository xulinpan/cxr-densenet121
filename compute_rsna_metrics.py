"""Compute external-validation metrics on RSNA for all four models.

Inputs (in model_comparison/):
    rsna_labels.csv
    rsna_predictions_densenet121.csv
    rsna_predictions_resnet50.csv
    rsna_predictions_efficientnet_b0.csv
    rsna_predictions_svd_svm.csv

Outputs:
    model_comparison/rsna_metrics.json          (per-model metrics + CIs, both label schemes)
    model_comparison/rsna_metrics.md            (human-readable summary)
    model_comparison/delong_rsna.json           (pairwise DeLong, both label schemes)
    model_comparison/delong_rsna.md             (human-readable summary)

Two label schemes:
    "target_any":  all 26,684 patients. positive = Target == 1 (Lung Opacity).
                   Matches the original challenge formulation.
    "clean":       only "Normal" vs "Lung Opacity" patients (drops
                   "No Lung Opacity / Not Normal"). Cleaner sensitivity analysis.

Thresholds (matching Kermany evaluation):
    Deep models: 0.5
    SVD-SVM:     0.0 (linear-SVM decision_function threshold)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)

# Reuse the DeLong implementation
from compute_delong_kermany import delong_roc_variance, delong_roc_test

OUT_DIR = Path("model_comparison")

DEEP_MODELS = {
    "CXR DenseNet-121": ("rsna_predictions_densenet121.csv", 0.5),
    "ImageNet ResNet-50": ("rsna_predictions_resnet50.csv", 0.5),
    "ImageNet EfficientNet-B0": ("rsna_predictions_efficientnet_b0.csv", 0.5),
}
CLASSICAL = {
    "SVD-SVM": ("rsna_predictions_svd_svm.csv", 0.0),
}
ALL_MODELS = {**DEEP_MODELS, **CLASSICAL}


def load_aligned(label_scheme: str):
    labels = pd.read_csv(OUT_DIR / "rsna_labels.csv")
    if label_scheme == "target_any":
        df = labels[["patientId", "target_any"]].rename(columns={"target_any": "y"})
    elif label_scheme == "clean":
        df = labels[labels["class"].isin(["Normal", "Lung Opacity"])].copy()
        df["y"] = (df["class"] == "Lung Opacity").astype(int)
        df = df[["patientId", "y"]]
    else:
        raise ValueError(label_scheme)

    out = df.set_index("patientId")
    aligned = {"y": out["y"].to_numpy(dtype=int)}
    aligned["index"] = out.index.tolist()
    aligned_scores = {}
    for name, (csv, _thr) in ALL_MODELS.items():
        preds = pd.read_csv(OUT_DIR / csv).set_index("patientId")
        s = preds.loc[out.index, "score"].to_numpy(dtype=float)
        aligned_scores[name] = s
    return aligned["y"], aligned_scores


def bootstrap_ci(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                 n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    metrics_list = {k: [] for k in ["accuracy", "precision", "sensitivity",
                                     "specificity", "f1", "auroc", "auprc"]}
    y_pred = (scores >= threshold).astype(int)
    point = compute_point_metrics(y_true, y_pred, scores)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        sb = scores[idx]
        pb = (sb >= threshold).astype(int)
        # Skip degenerate resamples (all one class) for AUROC/AUPRC
        for k, v in compute_point_metrics(yb, pb, sb, allow_nan=True).items():
            metrics_list[k].append(v)
    cis = {}
    for k, vals in metrics_list.items():
        arr = np.asarray([v for v in vals if v is not None and not np.isnan(v)])
        if len(arr) >= 100:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            cis[k] = {"point": point.get(k, float("nan")),
                      "ci95_low": float(lo), "ci95_high": float(hi),
                      "n_valid_resamples": int(len(arr))}
        else:
            cis[k] = {"point": point.get(k, float("nan")),
                      "ci95_low": float("nan"), "ci95_high": float("nan"),
                      "n_valid_resamples": int(len(arr))}
    return cis


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           scores: np.ndarray, allow_nan: bool = False) -> dict:
    out = {}
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        if allow_nan:
            out["precision"] = float("nan")
            out["sensitivity"] = float("nan")
            out["specificity"] = float("nan")
            out["f1"] = float("nan")
            out["auroc"] = float("nan")
            out["auprc"] = float("nan")
            return out
    try:
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["precision"] = float("nan")
    out["sensitivity"] = float(recall_score(y_true, y_pred, zero_division=0))
    # Specificity from confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        out["auroc"] = float(roc_auc_score(y_true, scores))
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, scores))
    except Exception:
        out["auprc"] = float("nan")
    return out


def confusion_dict(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return cm.tolist()


def run_scheme(scheme: str) -> dict:
    y, scores = load_aligned(scheme)
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    print(f"\n=== Label scheme: {scheme}  (n={len(y)}, pos={n_pos}, neg={n_neg}) ===")
    per_model = {}
    for name, (_csv, thr) in ALL_MODELS.items():
        s = scores[name]
        y_pred = (s >= thr).astype(int)
        cm = confusion_dict(y, y_pred)
        cis = bootstrap_ci(y, s, thr, n_boot=500, seed=42)
        per_model[name] = {
            "threshold": float(thr),
            "confusion_matrix": cm,
            **cis,
        }
        p = cis
        print(f"  {name:30s} "
              f"AUROC={p['auroc']['point']:.4f} [{p['auroc']['ci95_low']:.4f},{p['auroc']['ci95_high']:.4f}]  "
              f"Spec={p['specificity']['point']:.4f}  Sens={p['sensitivity']['point']:.4f}  "
              f"Acc={p['accuracy']['point']:.4f}")

    # DeLong pairwise
    print(f"  DeLong pairwise (scheme={scheme}):")
    names = list(scores.keys())
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff, z, p, _cov = delong_roc_test(y, scores[a], scores[b])
            pairs.append({"model_a": a, "model_b": b, "auc_diff": float(diff),
                          "z": float(z), "p_value": float(p)})
            print(f"    {a:30s} vs {b:30s}  delta={diff:+.4f}  z={z:+.3f}  p={p:.4g}")

    # DeLong CI for each model
    per_model_delong = {}
    for name in names:
        auc, var = delong_roc_variance(y, scores[name])
        se = float(np.sqrt(var))
        per_model_delong[name] = {
            "auroc": float(auc),
            "se": se,
            "ci95_low": float(max(0.0, auc - 1.96 * se)),
            "ci95_high": float(min(1.0, auc + 1.96 * se)),
        }

    return {
        "scheme": scheme,
        "n": int(len(y)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "per_model": per_model,
        "delong_per_model_auroc": per_model_delong,
        "delong_pairwise": pairs,
    }


def main():
    results = {}
    for scheme in ("target_any", "clean"):
        results[scheme] = run_scheme(scheme)

    (OUT_DIR / "rsna_metrics.json").write_text(json.dumps(results, indent=2))
    (OUT_DIR / "delong_rsna.json").write_text(json.dumps(
        {s: {"delong_pairwise": r["delong_pairwise"],
             "delong_per_model_auroc": r["delong_per_model_auroc"],
             "n": r["n"], "n_positive": r["n_positive"], "n_negative": r["n_negative"]}
         for s, r in results.items()},
        indent=2))

    # Markdown
    md = ["# RSNA external validation metrics", ""]
    for scheme, r in results.items():
        md.append(f"## Label scheme: `{scheme}`  (n={r['n']}, positives={r['n_positive']}, negatives={r['n_negative']})")
        md.append("")
        md.append("| Model | Acc | Prec | Sens | Spec | F1 | AUROC | AUPRC |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, m in r["per_model"].items():
            md.append(f"| {name} | "
                      f"{m['accuracy']['point']:.4f} [{m['accuracy']['ci95_low']:.4f}, {m['accuracy']['ci95_high']:.4f}] | "
                      f"{m['precision']['point']:.4f} | "
                      f"{m['sensitivity']['point']:.4f} [{m['sensitivity']['ci95_low']:.4f}, {m['sensitivity']['ci95_high']:.4f}] | "
                      f"{m['specificity']['point']:.4f} [{m['specificity']['ci95_low']:.4f}, {m['specificity']['ci95_high']:.4f}] | "
                      f"{m['f1']['point']:.4f} | "
                      f"{m['auroc']['point']:.4f} [{m['auroc']['ci95_low']:.4f}, {m['auroc']['ci95_high']:.4f}] | "
                      f"{m['auprc']['point']:.4f} |")
        md.append("")
        md.append("### DeLong pairwise AUROC tests")
        md.append("")
        md.append("| Model A | Model B | AUROC diff | z | p-value | Sig (p<0.05) |")
        md.append("|---|---|---:|---:|---:|---|")
        for p in r["delong_pairwise"]:
            sig = "**yes**" if p["p_value"] < 0.05 else "no"
            md.append(f"| {p['model_a']} | {p['model_b']} | {p['auc_diff']:+.4f} | {p['z']:+.3f} | {p['p_value']:.4g} | {sig} |")
        md.append("")
    (OUT_DIR / "rsna_metrics.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote rsna_metrics.json / .md and delong_rsna.json under {OUT_DIR}/")


if __name__ == "__main__":
    main()
