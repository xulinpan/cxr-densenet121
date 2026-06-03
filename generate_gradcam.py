"""Generate Grad-CAM overlays for DenseNet-121 false positives and false negatives.

Produces a single composite PNG figure suitable for direct inclusion in the
manuscript:

    paper/rendered/gradcam_panel.png

The figure is a 4-row x 6-col grid:
    Row 1: 6 Kermany false positives (predicted PNEUMONIA, label NORMAL)
    Row 2: 6 Kermany false negatives (predicted NORMAL, label PNEUMONIA)
    Row 3: 6 RSNA false positives  (predicted positive, true negative)
    Row 4: 6 RSNA false negatives (predicted negative, true positive)

Selection rule: highest-confidence errors per row (most-wrong cases).

Run on the same machine that hosts the model checkpoints and torch + the
chest_xray repo:

    pip install grad-cam matplotlib
    python generate_gradcam.py

Runtime: a few minutes on GPU, ~10 minutes on CPU.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchxrayvision as xrv
import pydicom
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
except ImportError as e:
    raise SystemExit(
        "pytorch-grad-cam is required. Install with: pip install grad-cam"
    ) from e


CKPT = Path("models_cxr_densenet121/cxr_densenet121_best.pt")
KERMANY_PRED = Path("models_cxr_densenet121/test_predictions.csv")
KERMANY_ROOT = Path(".")
RSNA_PRED = Path("model_comparison/rsna_predictions_densenet121.csv")
RSNA_LABELS = Path("model_comparison/rsna_labels.csv")
RSNA_DCM = Path("rsna-pneumonia-detection-challenge/stage_2_train_images")

OUT_PNG = Path("paper/rendered/gradcam_panel.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

N_PER_CELL = 6  # 6 examples per row


# ---------------------------------------------------------------------------


def build_model() -> nn.Module:
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 1)
    model.op_threshs = None
    model.apply_sigmoid = False
    obj = torch.load(CKPT, map_location="cpu")
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess_jpg(path: Path, image_size: int = 224) -> tuple[np.ndarray, torch.Tensor]:
    with Image.open(path) as im:
        im = im.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr_raw = np.asarray(im, dtype=np.float32)
    arr_norm = xrv.datasets.normalize(arr_raw, 255)
    tensor = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0).float()
    rgb_for_overlay = np.stack([arr_raw, arr_raw, arr_raw], axis=-1) / 255.0
    return rgb_for_overlay, tensor


def preprocess_dicom(path: Path, image_size: int = 224) -> tuple[np.ndarray, torch.Tensor]:
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min())
    else:
        arr = np.zeros_like(arr)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        arr = 1.0 - arr
    arr8 = (arr * 255.0).astype(np.uint8)
    im = Image.fromarray(arr8, mode="L").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr_raw = np.asarray(im, dtype=np.float32)
    arr_norm = xrv.datasets.normalize(arr_raw, 255)
    tensor = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0).float()
    rgb_for_overlay = np.stack([arr_raw, arr_raw, arr_raw], axis=-1) / 255.0
    return rgb_for_overlay, tensor


def pick_errors_kermany() -> tuple[list[Path], list[Path]]:
    df = pd.read_csv(KERMANY_PRED)
    # False positive = true_label 0, pred 1 → highest p_pneumonia
    fp = df[(df["true_label"] == 0) & (df["pred_label"] == 1)].sort_values("p_pneumonia", ascending=False)
    # False negative = true_label 1, pred 0 → lowest p_pneumonia
    fn = df[(df["true_label"] == 1) & (df["pred_label"] == 0)].sort_values("p_pneumonia", ascending=True)
    fp_paths = [KERMANY_ROOT / p.replace("\\", "/") for p in fp["path"].head(N_PER_CELL)]
    fn_paths = [KERMANY_ROOT / p.replace("\\", "/") for p in fn["path"].head(N_PER_CELL)]
    return fp_paths, fn_paths


def pick_errors_rsna() -> tuple[list[Path], list[Path]]:
    labels = pd.read_csv(RSNA_LABELS).rename(columns={"target_any": "y"})
    preds = pd.read_csv(RSNA_PRED).rename(columns={"score": "p"})
    df = labels.merge(preds, on="patientId")
    df["pred"] = (df["p"] >= 0.5).astype(int)
    fp = df[(df["y"] == 0) & (df["pred"] == 1)].sort_values("p", ascending=False)
    fn = df[(df["y"] == 1) & (df["pred"] == 0)].sort_values("p", ascending=True)
    fp_paths = [RSNA_DCM / f"{pid}.dcm" for pid in fp["patientId"].head(N_PER_CELL)]
    fn_paths = [RSNA_DCM / f"{pid}.dcm" for pid in fn["patientId"].head(N_PER_CELL)]
    return fp_paths, fn_paths


def cam_for(model: nn.Module, tensor: torch.Tensor, target_layer) -> np.ndarray:
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale = cam(input_tensor=tensor, targets=None)  # uses output[0] as target
    return grayscale[0]


def build_panel():
    model = build_model()
    target_layer = model.features.denseblock4

    kermany_fp, kermany_fn = pick_errors_kermany()
    rsna_fp, rsna_fn = pick_errors_rsna()

    rows = [
        ("Kermany FP (pred PNE, label NOR)", "jpg", kermany_fp),
        ("Kermany FN (pred NOR, label PNE)", "jpg", kermany_fn),
        ("RSNA FP (pred +, label −)", "dcm", rsna_fp),
        ("RSNA FN (pred −, label +)", "dcm", rsna_fn),
    ]

    fig, axes = plt.subplots(len(rows), N_PER_CELL,
                             figsize=(2.0 * N_PER_CELL, 2.0 * len(rows)))
    for r, (label, kind, paths) in enumerate(rows):
        for c, p in enumerate(paths):
            if not p.exists():
                axes[r, c].text(0.5, 0.5, f"missing\n{p.name}", ha="center", va="center",
                                transform=axes[r, c].transAxes, fontsize=7)
                axes[r, c].set_axis_off()
                continue
            try:
                if kind == "jpg":
                    rgb, tensor = preprocess_jpg(p)
                else:
                    rgb, tensor = preprocess_dicom(p)
                cam_gray = cam_for(model, tensor, target_layer)
                overlay = show_cam_on_image(rgb, cam_gray, use_rgb=True, image_weight=0.55)
                axes[r, c].imshow(overlay)
            except Exception as e:
                axes[r, c].text(0.5, 0.5, f"err: {type(e).__name__}", ha="center", va="center",
                                transform=axes[r, c].transAxes, fontsize=7)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(label, fontsize=8, rotation=90)

    fig.suptitle("Grad-CAM on CXR-pretrained DenseNet-121 errors", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    build_panel()
