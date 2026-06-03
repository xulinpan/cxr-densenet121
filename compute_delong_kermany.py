"""Paired AUROC comparison (DeLong) across all four models on the Kermany test set.

Outputs:
  model_comparison/delong_kermany.json  (pairwise z, p-values, and variance estimates)
  model_comparison/delong_kermany.md    (human-readable table)
  models_linear_c1/test_predictions.csv (regenerated SVD-SVM scores if missing)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# --- DeLong's test for paired AUROCs --------------------------------------
# Reference implementation: Sun and Xu, "Fast Implementation of DeLong's
# Algorithm for Comparing the Areas Under Correlated Receiver Operating
# Characteristic Curves" (IEEE Signal Processing Letters, 2014). Adapted from
# the well-known public reference port (yandexdataschool / scikit-bio variants).


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_variance(ground_truth: np.ndarray, predictions: np.ndarray):
    """Single-model AUROC variance. Returns (auc, var_scalar)."""
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    m = label_1_count
    n = len(ground_truth) - m
    sorted_preds = predictions[order]
    pos = sorted_preds[:m]
    neg = sorted_preds[m:]
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(sorted_preds)
    auc = float(tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    # Variances of v01 across positives and v10 across negatives
    var01 = float(np.var(v01, ddof=1)) if m > 1 else 0.0
    var10 = float(np.var(v10, ddof=1)) if n > 1 else 0.0
    var = var01 / m + var10 / n
    return auc, var


def delong_roc_test(ground_truth: np.ndarray, predictions_one: np.ndarray, predictions_two: np.ndarray):
    """Returns (auc_diff, z, p_two_sided, cov_matrix)."""
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    preds = np.vstack([predictions_one, predictions_two])
    predictions_sorted_transposed = preds[:, order]
    aucs, delongcov = _fast_delong(predictions_sorted_transposed, label_1_count)
    diff = aucs[0] - aucs[1]
    var = delongcov[0, 0] + delongcov[1, 1] - 2 * delongcov[0, 1]
    if var <= 0:
        return diff, float("nan"), float("nan"), delongcov
    z = diff / np.sqrt(var)
    # two-sided p via normal approximation
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(diff), float(z), float(p), delongcov


# --- Load predictions ------------------------------------------------------
ROOT = Path(".")


def regenerate_svd_svm_scores() -> pd.DataFrame:
    """SVD-SVM was saved without probability outputs; regenerate decision_function scores."""
    from PIL import Image
    import joblib

    bundle = joblib.load(ROOT / "models_linear_c1/svd_svm_chest_xray.joblib")
    pipeline = bundle["model"]
    image_size = bundle["image_size"]
    class_names = bundle["class_names"]
    pneumonia_idx = list(class_names).index("PNEUMONIA")

    test_dir = ROOT / "test"
    rows = []
    for class_name, label in [("NORMAL", 0), ("PNEUMONIA", 1)]:
        for p in sorted((test_dir / class_name).iterdir()):
            if not p.is_file():
                continue
            with Image.open(p) as im:
                im = im.convert("L").resize((image_size, image_size), Image.Resampling.LANCZOS)
                arr = np.asarray(im, dtype=np.float32).reshape(1, -1) / 255.0
            score = pipeline.decision_function(arr)[0]
            # For linear SVC with class order from fit, positive score == positive class.
            # Verify sign by checking class order; if pneumonia is class 1 in classes_, positive score = pneumonia.
            svc = pipeline.named_steps["svm"]
            classes = list(svc.classes_)
            if classes.index(1) == 0:  # if pneumonia is the first class, sign flips
                score = -score
            rows.append({
                "path": str(p.relative_to(ROOT)).replace("/", "\\"),
                "true_label": label,
                "true_class": class_name,
                "score": float(score),
            })
    df = pd.DataFrame(rows)
    out = ROOT / "models_linear_c1/test_predictions.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(df)} rows")
    return df


def load_scores() -> dict[str, pd.DataFrame]:
    sources = {
        "CXR DenseNet-121": "models_cxr_densenet121/test_predictions.csv",
        "ImageNet ResNet-50": "models_resnet50_imagenet/test_predictions.csv",
        "ImageNet EfficientNet-B0": "models_efficientnet_b0_imagenet/test_predictions.csv",
    }
    out = {}
    for name, rel in sources.items():
        df = pd.read_csv(ROOT / rel)
        df = df[["path", "true_label", "p_pneumonia"]].rename(columns={"p_pneumonia": "score"})
        out[name] = df

    svd_path = ROOT / "models_linear_c1/test_predictions.csv"
    if not svd_path.exists():
        regenerate_svd_svm_scores()
    svd = pd.read_csv(svd_path)[["path", "true_label", "score"]]
    out["SVD-SVM"] = svd
    return out


def align(dfs: dict[str, pd.DataFrame]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    # Use deep models as reference (their ordering should match each other);
    # align SVD-SVM by path. Build a common index of basenames.
    def basename(p: str) -> str:
        return p.replace("\\", "/").split("/")[-1]

    base_ref = None
    for name, df in dfs.items():
        df["_key"] = df["path"].apply(basename)
        if base_ref is None:
            base_ref = df[["_key", "true_label"]].copy()
        else:
            merged = base_ref.merge(df[["_key", "true_label"]], on="_key", suffixes=("", f"_{name}"))
            assert (merged["true_label"] == merged[f"true_label_{name}"]).all(), f"label mismatch for {name}"

    common_keys = list(base_ref["_key"])
    aligned = {}
    for name, df in dfs.items():
        d = df.set_index("_key").loc[common_keys]
        aligned[name] = d["score"].to_numpy(dtype=float)
    y = base_ref.set_index("_key").loc[common_keys, "true_label"].to_numpy(dtype=int)
    return y, aligned


# --- Main ------------------------------------------------------------------

def main():
    dfs = load_scores()
    y, scores = align(dfs)
    print(f"Aligned n={len(y)}, positives={y.sum()}, negatives={(y==0).sum()}")
    print("Per-model AUROC (DeLong):")
    aurocs = {}
    for name, s in scores.items():
        auc, var = delong_roc_variance(y, s)
        se = float(np.sqrt(var))
        ci_low = max(0.0, auc - 1.96 * se)
        ci_high = min(1.0, auc + 1.96 * se)
        aurocs[name] = {"auroc": float(auc), "se": se, "ci95_low": float(ci_low), "ci95_high": float(ci_high)}
        print(f"  {name:30s}  AUROC={auc:.4f}  SE={se:.4f}  95%CI=[{ci_low:.4f}, {ci_high:.4f}]")

    print("\nPairwise DeLong tests (two-sided):")
    pairs = []
    names = list(scores.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff, z, p, cov = delong_roc_test(y, scores[a], scores[b])
            pairs.append({"model_a": a, "model_b": b, "auc_diff": diff, "z": z, "p_value": p})
            print(f"  {a:30s} vs {b:30s}  delta={diff:+.4f}  z={z:+.3f}  p={p:.4g}")

    out = {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "per_model_auroc": aurocs,
        "pairwise_delong": pairs,
    }
    out_dir = ROOT / "model_comparison"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "delong_kermany.json").write_text(json.dumps(out, indent=2))

    # Markdown table
    md = ["# DeLong pairwise AUROC comparison on Kermany test set", "",
          f"n = {out['n']} (positives = {out['n_positive']}, negatives = {out['n_negative']})", "",
          "## Per-model AUROC with DeLong SE", "",
          "| Model | AUROC | 95% CI |",
          "|---|---:|---|"]
    for name, d in aurocs.items():
        md.append(f"| {name} | {d['auroc']:.4f} | [{d['ci95_low']:.4f}, {d['ci95_high']:.4f}] |")
    md.append("")
    md.append("## Pairwise tests")
    md.append("")
    md.append("| Model A | Model B | AUROC diff | z | p-value | Sig (p<0.05) |")
    md.append("|---|---|---:|---:|---:|---|")
    for p in pairs:
        sig = "**yes**" if p["p_value"] < 0.05 else "no"
        md.append(f"| {p['model_a']} | {p['model_b']} | {p['auc_diff']:+.4f} | {p['z']:+.3f} | {p['p_value']:.4g} | {sig} |")
    (out_dir / "delong_kermany.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {out_dir/'delong_kermany.json'} and {out_dir/'delong_kermany.md'}")


if __name__ == "__main__":
    main()
