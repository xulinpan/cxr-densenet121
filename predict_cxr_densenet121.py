from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchxrayvision as xrv
from PIL import Image


CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def build_model(weights: str) -> nn.Module:
    model = xrv.models.DenseNet(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model.op_threshs = None
    model.apply_sigmoid = False
    return model


def load_image(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("L")
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
    arr = xrv.datasets.normalize(arr, 255)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict NORMAL or PNEUMONIA with the CXR DenseNet-121 model.")
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models_cxr_densenet121/cxr_densenet121_best.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    threshold = float(config["threshold"])

    model = build_model(config["weights"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = load_image(args.image_path, int(config["image_size"])).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(image)).item()

    pred_label = int(prob >= threshold)
    print(f"Prediction: {CLASS_NAMES[pred_label]}")
    print(f"P(PNEUMONIA): {prob:.4f}")
    print(f"P(NORMAL): {1.0 - prob:.4f}")
    print(f"Threshold: {threshold:.4f}")


if __name__ == "__main__":
    main()
