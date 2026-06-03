"""Probabilistic calibration analysis for the three deep models on Kermany + RSNA.

Metrics:
    Brier score (lower = better; perfectly miscalibrated random = 0.25)
    Expected Calibration Error (ECE), 10 equal-width bins
    Maximum Calibration Error (MCE)
    Logistic-regression calibration intercept and slope
        (intercept ~ 0 and slope ~ 1 indicate good calibration)

Outputs:
    model_comparison/calibration.json
    model_comparison/calibration.md
    paper/rendered/reliability_diagram.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("model_comparison")
FIG_DIR = Path("paper/rendered")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def brier(y_true: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y_true) ** 2))


def ece_mce(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
    """Equal-width bin ECE / MCE."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    mce = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "count": 0,
                         "mean_p": float("nan"), "mean_y": float("nan"), "gap": float("nan")})
            continue
        mean_p = float(p[mask].mean())
        mean_y = float(y_true[mask].mean())
        gap = abs(mean_p - mean_y)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins.append({"lo": float(lo), "hi": float(hi), "count": count,
                     "mean_p": mean_p, "mean_y": mean_y, "gap": float(gap)})
    return float(ece), float(mce), bins


def calibration_logit(y_true: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit y ~ a + b * logit(p). a=0, b=1 means perfectly calibrated.

    Uses logistic regression on logit(p) as a single predictor.
    """
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    logit = np.log(pc / (1.0 - pc))
    clf = LogisticRegression(fit_intercept=True, C=1e6, solver="lbfgs")
    clf.fit(logit.reshape(-1, 1), y_true)
    return float(clf.intercept_[0]), float(clf.coef_[0, 0])


def compute_one(y_true: np.ndarray, p: np.ndarray) -> dict:
    e, m, bins = ece_mce(y_true, p)
    a, b = calibration_logit(y_true, p)
    return {
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "brier": brier(y_true, p),
        "ece_10bin": e,
        "mce_10bin": m,
        "calibration_intercept": a,
        "calibration_slope": b,
        "bins": bins,
    }


def load_kermany():
    """Load Kermany test predictions for the three deep models."""
    dn = pd.read_csv("models_cxr_densenet121/test_predictions.csv")
    rn = pd.read_csv("models_resnet50_imagenet/test_predictions.csv")
    ef = pd.read_csv("models_efficientnet_b0_imagenet/test_predictions.csv")
    # Align by path basename
    def base(p): return p.replace("\\", "/").split("/")[-1]
    for df in (dn, rn, ef):
        df["_key"] = df["path"].apply(base)
    ref = dn[["_key", "true_label"]].copy()
    y = ref["true_label"].to_numpy(dtype=int)
    scores = {
        "CXR DenseNet-121": dn.set_index("_key").loc[ref["_key"], "p_pneumonia"].to_numpy(),
        "ImageNet ResNet-50": rn.set_index("_key").loc[ref["_key"], "p_pneumonia"].to_numpy(),
        "ImageNet EfficientNet-B0": ef.set_index("_key").loc[ref["_key"], "p_pneumonia"].to_numpy(),
    }
    return y, scores


def load_rsna(scheme: str):
    labels = pd.read_csv(OUT_DIR / "rsna_labels.csv")
    if scheme == "target_any":
        df = labels[["patientId", "target_any"]].rename(columns={"target_any": "y"})
    elif scheme == "clean":
        df = labels[labels["class"].isin(["Normal", "Lung Opacity"])].copy()
        df["y"] = (df["class"] == "Lung Opacity").astype(int)
        df = df[["patientId", "y"]]
    else:
        raise ValueError(scheme)
    df = df.set_index("patientId")
    y = df["y"].to_numpy(dtype=int)
    sources = {
        "CXR DenseNet-121": "rsna_predictions_densenet121.csv",
        "ImageNet ResNet-50": "rsna_predictions_resnet50.csv",
        "ImageNet EfficientNet-B0": "rsna_predictions_efficientnet_b0.csv",
    }
    scores = {}
    for name, csv in sources.items():
        preds = pd.read_csv(OUT_DIR / csv).set_index("patientId")
        scores[name] = preds.loc[df.index, "score"].to_numpy()
    return y, scores


def reliability_plot(results: dict, out_path: Path):
    """3x3 grid: rows = cohorts, cols = models."""
    cohorts = [("Kermany internal", "kermany"),
               ("RSNA external (target_any)", "rsna_target_any"),
               ("RSNA external (clean)", "rsna_clean")]
    models = ["CXR DenseNet-121", "ImageNet ResNet-50", "ImageNet EfficientNet-B0"]
    fig, axes = plt.subplots(len(cohorts), len(models),
                             figsize=(4.0 * len(models), 3.2 * len(cohorts)),
                             sharex=True, sharey=True)
    for r, (cohort_label, cohort_key) in enumerate(cohorts):
        for c, model in enumerate(models):
            ax = axes[r, c]
            bins = results[cohort_key][model]["bins"]
            mp = np.array([b["mean_p"] for b in bins])
            my = np.array([b["mean_y"] for b in bins])
            counts = np.array([b["count"] for b in bins])
            mask = counts > 0
            ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="Perfect")
            ax.plot(mp[mask], my[mask], marker="o", color="#1f4e79", lw=2,
                    label="Empirical")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            res = results[cohort_key][model]
            ax.text(0.02, 0.98,
                    f"Brier {res['brier']:.3f}\nECE {res['ece_10bin']:.3f}\n"
                    f"a={res['calibration_intercept']:.2f}, b={res['calibration_slope']:.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="none"))
            if r == 0:
                ax.set_title(model, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{cohort_label}\nObserved frequency", fontsize=9)
            if r == len(cohorts) - 1:
                ax.set_xlabel("Predicted probability", fontsize=9)
    fig.suptitle("Reliability diagrams (10 equal-width bins)", fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    results = {}

    print("=== Kermany internal ===")
    y, scores = load_kermany()
    results["kermany"] = {}
    for name, s in scores.items():
        r = compute_one(y, s)
        results["kermany"][name] = r
        print(f"  {name:30s} Brier={r['brier']:.4f} ECE={r['ece_10bin']:.4f} "
              f"MCE={r['mce_10bin']:.4f} a={r['calibration_intercept']:+.3f} "
              f"b={r['calibration_slope']:.3f}")

    for scheme in ("target_any", "clean"):
        print(f"\n=== RSNA {scheme} ===")
        y, scores = load_rsna(scheme)
        key = f"rsna_{scheme}"
        results[key] = {}
        for name, s in scores.items():
            r = compute_one(y, s)
            results[key][name] = r
            print(f"  {name:30s} Brier={r['brier']:.4f} ECE={r['ece_10bin']:.4f} "
                  f"MCE={r['mce_10bin']:.4f} a={r['calibration_intercept']:+.3f} "
                  f"b={r['calibration_slope']:.3f}")

    (OUT_DIR / "calibration.json").write_text(json.dumps(results, indent=2))

    # Markdown summary
    md = ["# Calibration metrics on Kermany and RSNA", ""]
    for cohort_key, cohort_label in [
        ("kermany", "Kermany internal"),
        ("rsna_target_any", "RSNA external (target_any)"),
        ("rsna_clean", "RSNA external (clean)"),
    ]:
        md.append(f"## {cohort_label}")
        md.append("")
        md.append("| Model | n | Brier | ECE (10-bin) | MCE | Cal. intercept | Cal. slope |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, r in results[cohort_key].items():
            md.append(f"| {name} | {r['n']} | {r['brier']:.4f} | {r['ece_10bin']:.4f} | "
                      f"{r['mce_10bin']:.4f} | {r['calibration_intercept']:+.3f} | "
                      f"{r['calibration_slope']:.3f} |")
        md.append("")
    (OUT_DIR / "calibration.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {OUT_DIR/'calibration.json'} and {OUT_DIR/'calibration.md'}")

    reliability_plot(results, FIG_DIR / "reliability_diagram.png")


if __name__ == "__main__":
    main()
