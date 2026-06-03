"""External-validation inference on the RSNA Pneumonia Detection Challenge.

Runs all four trained models on the RSNA challenge's *labeled* training set
(stage_2_train_images + stage_2_train_labels.csv + stage_2_detailed_class_info.csv)
and writes one CSV of probability scores per model.

The RSNA challenge's official test set has no public labels, so the labeled
training set is the standard cohort used for external validation in the
literature.

Run on a machine that has the trained model checkpoints and torch installed:

    python infer_rsna.py

Outputs to model_comparison/:
    rsna_predictions_densenet121.csv
    rsna_predictions_resnet50.csv
    rsna_predictions_efficientnet_b0.csv
    rsna_predictions_svd_svm.csv
    rsna_labels.csv

Each prediction CSV has columns: patientId, score (probability/decision value).
Labels CSV has columns: patientId, target_any (0/1 Lung Opacity), class (Normal /
No Lung Opacity Not Normal / Lung Opacity).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchxrayvision as xrv
import torchvision.models as tv_models
import torch.nn as nn

import joblib


RSNA_ROOT = Path("rsna-pneumonia-detection-challenge")
IMG_DIR = RSNA_ROOT / "stage_2_train_images"
LABELS_CSV = RSNA_ROOT / "stage_2_train_labels.csv"
CLASS_INFO_CSV = RSNA_ROOT / "stage_2_detailed_class_info.csv"

OUT_DIR = Path("model_comparison")
OUT_DIR.mkdir(exist_ok=True)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Labels


def build_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABELS_CSV)
    class_info = pd.read_csv(CLASS_INFO_CSV).drop_duplicates(subset=["patientId"])
    target_any = labels.groupby("patientId")["Target"].max().reset_index()
    target_any.columns = ["patientId", "target_any"]
    df = target_any.merge(class_info, on="patientId", how="inner")
    df = df.sort_values("patientId").reset_index(drop=True)
    print(f"Built labels for {len(df)} unique patients.")
    print("target_any distribution:")
    print(df["target_any"].value_counts())
    print("class distribution:")
    print(df["class"].value_counts())
    out = OUT_DIR / "rsna_labels.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    return df


# ---------------------------------------------------------------------------
# DICOM reader


def read_dicom_pil(dcm_path: Path) -> Image.Image:
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array
    # Handle MONOCHROME1 by inverting
    photometric = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
    arr = arr.astype(np.float32)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min())
    else:
        arr = np.zeros_like(arr)
    if photometric == "MONOCHROME1":
        arr = 1.0 - arr
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


# ---------------------------------------------------------------------------
# Datasets matching each model's training preprocessing exactly


class XrvDicomDataset(Dataset):
    """TorchXRayVision DenseNet-121 preprocessing — matches train_cxr_densenet121.py."""

    def __init__(self, patient_ids: list[str], image_size: int = 224):
        self.patient_ids = patient_ids
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int):
        pid = self.patient_ids[idx]
        img = read_dicom_pil(IMG_DIR / f"{pid}.dcm")
        img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        arr = xrv.datasets.normalize(arr, 255)
        tensor = torch.from_numpy(arr).unsqueeze(0).float()
        return tensor, pid


class ImageNetDicomDataset(Dataset):
    """torchvision ImageNet preprocessing — matches train_torchvision_baseline.py."""

    def __init__(self, patient_ids: list[str], image_size: int = 224):
        self.patient_ids = patient_ids
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int):
        pid = self.patient_ids[idx]
        img = read_dicom_pil(IMG_DIR / f"{pid}.dcm")
        img = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        return tensor, pid


# ---------------------------------------------------------------------------
# Model builders


def _extract_state_dict(checkpoint_path: Path) -> dict:
    """Checkpoints are saved as {'model_state_dict': ..., 'config': ..., ...}."""
    obj = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    return obj  # already a raw state_dict


def build_densenet121_cxr(checkpoint_path: Path) -> nn.Module:
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 1)
    model.op_threshs = None
    model.apply_sigmoid = False
    model.load_state_dict(_extract_state_dict(checkpoint_path))
    model.eval()
    return model


def build_resnet50(checkpoint_path: Path) -> nn.Module:
    model = tv_models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(_extract_state_dict(checkpoint_path))
    model.eval()
    return model


def build_efficientnet_b0(checkpoint_path: Path) -> nn.Module:
    model = tv_models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model.load_state_dict(_extract_state_dict(checkpoint_path))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference loop


def run_deep_inference(model: nn.Module, dataset: Dataset, batch_size: int,
                       num_workers: int, device: torch.device, label: str) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    model = model.to(device)
    ids: list[str] = []
    scores: list[float] = []
    sigmoid = nn.Sigmoid()
    start = time.perf_counter()
    with torch.no_grad():
        for batch_idx, (tensors, pids) in enumerate(loader):
            tensors = tensors.to(device, non_blocking=True)
            logits = model(tensors).squeeze(-1)
            probs = sigmoid(logits).cpu().numpy().tolist()
            ids.extend(pids)
            scores.extend(probs)
            if (batch_idx + 1) % 50 == 0:
                elapsed = time.perf_counter() - start
                rate = len(ids) / elapsed
                print(f"[{label}] {len(ids)}/{len(dataset)} ({rate:.1f} img/s)")
    elapsed = time.perf_counter() - start
    print(f"[{label}] DONE: {len(ids)} images in {elapsed:.1f}s ({len(ids)/elapsed:.1f} img/s)")
    return pd.DataFrame({"patientId": ids, "score": scores})


def run_svd_svm_inference(patient_ids: list[str]) -> pd.DataFrame:
    bundle = joblib.load("models_linear_c1/svd_svm_chest_xray.joblib")
    pipeline = bundle["model"]
    image_size = bundle["image_size"]  # 64
    svc = pipeline.named_steps["svm"]
    classes = list(svc.classes_)
    flip_sign = classes.index(1) == 0  # if PNEUMONIA is first, decision sign is inverted
    rows = []
    start = time.perf_counter()
    for i, pid in enumerate(patient_ids):
        img = read_dicom_pil(IMG_DIR / f"{pid}.dcm")
        img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32).reshape(1, -1) / 255.0
        score = float(pipeline.decision_function(arr)[0])
        if flip_sign:
            score = -score
        rows.append({"patientId": pid, "score": score})
        if (i + 1) % 1000 == 0:
            elapsed = time.perf_counter() - start
            print(f"[svd_svm] {i+1}/{len(patient_ids)} ({(i+1)/elapsed:.1f} img/s)")
    elapsed = time.perf_counter() - start
    print(f"[svd_svm] DONE: {len(patient_ids)} images in {elapsed:.1f}s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["densenet121", "resnet50", "efficientnet_b0", "svd_svm"],
                        help="Subset of models to run")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0,
                        help="If > 0, only run on this many patients (for quick smoke test)")
    args = parser.parse_args()

    labels = build_labels()
    patient_ids = labels["patientId"].tolist()
    if args.limit > 0:
        patient_ids = patient_ids[: args.limit]
        print(f"Limited to first {len(patient_ids)} patients (smoke test).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if "densenet121" in args.models:
        ckpt = Path("models_cxr_densenet121/cxr_densenet121_best.pt")
        print(f"\n=== CXR DenseNet-121 ({ckpt}) ===")
        model = build_densenet121_cxr(ckpt)
        ds = XrvDicomDataset(patient_ids)
        df = run_deep_inference(model, ds, args.batch_size, args.num_workers, device, "densenet121")
        df.to_csv(OUT_DIR / "rsna_predictions_densenet121.csv", index=False)
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if "resnet50" in args.models:
        ckpt = Path("models_resnet50_imagenet/resnet50_best.pt")
        print(f"\n=== ImageNet ResNet-50 ({ckpt}) ===")
        model = build_resnet50(ckpt)
        ds = ImageNetDicomDataset(patient_ids)
        df = run_deep_inference(model, ds, args.batch_size, args.num_workers, device, "resnet50")
        df.to_csv(OUT_DIR / "rsna_predictions_resnet50.csv", index=False)
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if "efficientnet_b0" in args.models:
        ckpt = Path("models_efficientnet_b0_imagenet/efficientnet_b0_best.pt")
        print(f"\n=== ImageNet EfficientNet-B0 ({ckpt}) ===")
        model = build_efficientnet_b0(ckpt)
        ds = ImageNetDicomDataset(patient_ids)
        df = run_deep_inference(model, ds, args.batch_size, args.num_workers, device, "efficientnet_b0")
        df.to_csv(OUT_DIR / "rsna_predictions_efficientnet_b0.csv", index=False)
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if "svd_svm" in args.models:
        print("\n=== SVD-SVM (CPU) ===")
        df = run_svd_svm_inference(patient_ids)
        df.to_csv(OUT_DIR / "rsna_predictions_svd_svm.csv", index=False)

    print("\nAll done. CSVs written to model_comparison/.")


if __name__ == "__main__":
    main()
