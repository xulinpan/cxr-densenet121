from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from train_cxr_densenet121 import ChestXrayDataset, build_model as build_cxr_densenet, image_records
from train_torchvision_baseline import ChestXrayImageNetDataset, build_model as build_torchvision_model


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_deep_model(
    name: str,
    checkpoint_path: Path,
    records: list[tuple[Path, int]],
    batch_size: int,
    device: torch.device,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]

    if "weights" in config:
        model = build_cxr_densenet(config["weights"])
        dataset = ChestXrayDataset(records, int(config["image_size"]))
    else:
        model = build_torchvision_model(config["model_name"], bool(config["pretrained"]))
        dataset = ChestXrayImageNetDataset(records, int(config["image_size"]))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    # Warmup excludes image loading from the reported timing but wakes CUDA kernels.
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            images = images.to(device)
            _ = model(images)
            if i >= 1:
                break
    sync_if_cuda(device)

    n = 0
    start = time.perf_counter()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            _ = torch.sigmoid(model(images))
            n += images.size(0)
    sync_if_cuda(device)
    elapsed = time.perf_counter() - start

    return {
        "model": name,
        "device": str(device),
        "n_images": n,
        "seconds": elapsed,
        "images_per_second": n / elapsed,
        "milliseconds_per_image": elapsed * 1000 / n,
    }


def load_svd_image(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("L")
        img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr.reshape(-1)


def time_svd_svm(records: list[tuple[Path, int]]) -> dict:
    bundle = joblib.load("models/svd_svm_chest_xray.joblib")
    model = bundle["model"]
    image_size = int(bundle["image_size"])

    start = time.perf_counter()
    x = np.vstack([load_svd_image(path, image_size) for path, _ in records])
    _ = model.predict_proba(x)
    elapsed = time.perf_counter() - start
    n = len(records)
    return {
        "model": "SVD-SVM",
        "device": "cpu",
        "n_images": n,
        "seconds": elapsed,
        "images_per_second": n / elapsed,
        "milliseconds_per_image": elapsed * 1000 / n,
    }


def print_table(rows: list[dict]) -> None:
    print("| Model | Device | Images | Seconds | Images/sec | ms/image |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['model']} | {row['device']} | {row['n_images']} | "
            f"{row['seconds']:.3f} | {row['images_per_second']:.2f} | {row['milliseconds_per_image']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare inference speed across trained chest X-ray models.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("model_comparison/model_speed.json"))
    args = parser.parse_args()

    records = image_records(args.data_dir / "test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [
        time_svd_svm(records),
        time_deep_model(
            "CXR-pretrained DenseNet-121",
            Path("models_cxr_densenet121/cxr_densenet121_best.pt"),
            records,
            args.batch_size,
            device,
        ),
        time_deep_model(
            "ImageNet ResNet-50",
            Path("models_resnet50_imagenet/resnet50_best.pt"),
            records,
            args.batch_size,
            device,
        ),
        time_deep_model(
            "ImageNet EfficientNet-B0",
            Path("models_efficientnet_b0_imagenet/efficientnet_b0_best.pt"),
            records,
            args.batch_size,
            device,
        ),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print_table(rows)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
