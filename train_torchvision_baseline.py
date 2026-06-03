from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class RunConfig:
    model_name: str
    pretrained: bool
    image_size: int
    val_fraction: float
    batch_size: int
    epochs: int
    lr_head: float
    lr_backbone: float
    weight_decay: float
    freeze_backbone_epochs: int
    threshold: float
    seed: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_records(split_dir: Path) -> list[tuple[Path, int]]:
    records: list[tuple[Path, int]] = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append((path, label))
    if not records:
        raise ValueError(f"No images found in {split_dir}")
    return records


def stratified_train_val_split(
    records: list[tuple[Path, int]], val_fraction: float, seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    for label in range(len(CLASS_NAMES)):
        label_records = [record for record in records if record[1] == label]
        rng.shuffle(label_records)
        n_val = max(1, int(round(len(label_records) * val_fraction)))
        val.extend(label_records[:n_val])
        train.extend(label_records[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def limit_per_class(records: list[tuple[Path, int]], max_per_class: int | None, seed: int) -> list[tuple[Path, int]]:
    if max_per_class is None:
        return records

    rng = random.Random(seed)
    limited: list[tuple[Path, int]] = []
    for label in range(len(CLASS_NAMES)):
        label_records = [record for record in records if record[1] == label]
        rng.shuffle(label_records)
        limited.extend(label_records[:max_per_class])
    rng.shuffle(limited)
    return limited


class ChestXrayImageNetDataset(Dataset):
    def __init__(self, records: list[tuple[Path, int]], image_size: int, augment: bool = False):
        self.records = records
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.records[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.augment and random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0

        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        target = torch.tensor(float(label), dtype=torch.float32)
        return tensor, target


def build_model(model_name: str, pretrained: bool) -> nn.Module:
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif model_name == "densenet121_imagenet":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def is_head_parameter(model_name: str, name: str) -> bool:
    if model_name.startswith("resnet"):
        return name.startswith("fc.")
    if model_name == "efficientnet_b0":
        return name.startswith("classifier.")
    if model_name == "densenet121_imagenet":
        return name.startswith("classifier.")
    return False


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = trainable or is_head_parameter(model_name, name)


def make_optimizer(
    model: nn.Module, model_name: str, lr_head: float, lr_backbone: float, weight_decay: float
) -> torch.optim.Optimizer:
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_head_parameter(model_name, name):
            head_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = [{"params": head_params, "lr": lr_head}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def class_pos_weight(records: list[tuple[Path, int]], device: torch.device) -> torch.Tensor:
    labels = np.asarray([label for _, label in records])
    positives = max(1, int(labels.sum()))
    negatives = max(1, int(len(labels) - labels.sum()))
    return torch.tensor([negatives / positives], dtype=torch.float32, device=device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        targets = targets.to(device).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * images.size(0)
        total_count += images.size(0)

    return total_loss / max(1, total_count)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[float] = []
    y_prob: list[float] = []
    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = images.to(device)
        probs = torch.sigmoid(model(images)).squeeze(1).detach().cpu().numpy()
        y_prob.extend(probs.tolist())
        y_true.extend(targets.numpy().tolist())
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_prob, dtype=np.float32)


def metrics_from_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": recall_score(1 - y_true, 1 - y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def print_metrics(name: str, metrics: dict) -> None:
    print(f"\n{name} metrics")
    for key in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc", "auprc"]:
        print(f"{key:20s}: {metrics[key]:.4f}")
    print(f"confusion_matrix     : {metrics['confusion_matrix']}")


def write_predictions(path: Path, records: list[tuple[Path, int]], y_prob: np.ndarray, threshold: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_label", "true_class", "p_pneumonia", "pred_label", "pred_class"])
        for (image_path, true_label), prob in zip(records, y_prob):
            pred_label = int(prob >= threshold)
            writer.writerow([image_path, true_label, CLASS_NAMES[true_label], float(prob), pred_label, CLASS_NAMES[pred_label]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train torchvision CNN baselines for pneumonia classification.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--model-name",
        choices=["resnet18", "resnet50", "efficientnet_b0", "densenet121_imagenet"],
        default="resnet50",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Train from random initialization.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-val-per-class", type=int, default=None)
    parser.add_argument("--max-test-per-class", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    pretrained = not args.no_pretrained
    output_dir = args.output_dir or Path(f"models_{args.model_name}_{'imagenet' if pretrained else 'scratch'}")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {args.model_name}; pretrained={pretrained}")

    train_records_all = image_records(args.data_dir / "train")
    test_records = image_records(args.data_dir / "test")
    train_records, val_records = stratified_train_val_split(train_records_all, args.val_fraction, args.seed)
    train_records = limit_per_class(train_records, args.max_train_per_class, args.seed)
    val_records = limit_per_class(val_records, args.max_val_per_class, args.seed)
    test_records = limit_per_class(test_records, args.max_test_per_class, args.seed)
    print(f"Train/val/test sizes: {len(train_records)}/{len(val_records)}/{len(test_records)}")

    train_loader = DataLoader(
        ChestXrayImageNetDataset(train_records, args.image_size, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ChestXrayImageNetDataset(val_records, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        ChestXrayImageNetDataset(test_records, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.model_name, pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_pos_weight(train_records, device))

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"{args.model_name}_best.pt"
    history: list[dict] = []
    best_auroc = -1.0

    for epoch in range(1, args.epochs + 1):
        backbone_trainable = epoch > args.freeze_backbone_epochs
        set_backbone_trainable(model, args.model_name, backbone_trainable)
        optimizer = make_optimizer(model, args.model_name, args.lr_head, args.lr_backbone, args.weight_decay)

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        y_val, p_val = predict_loader(model, val_loader, device)
        val_metrics = metrics_from_probs(y_val, p_val, args.threshold)
        row = {"epoch": epoch, "train_loss": train_loss, "backbone_trainable": backbone_trainable, **val_metrics}
        history.append(row)
        print(f"\nEpoch {epoch}/{args.epochs} - loss={train_loss:.4f} - val_auroc={val_metrics['auroc']:.4f}")

        if val_metrics["auroc"] > best_auroc:
            best_auroc = val_metrics["auroc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(
                        RunConfig(
                            model_name=args.model_name,
                            pretrained=pretrained,
                            image_size=args.image_size,
                            val_fraction=args.val_fraction,
                            batch_size=args.batch_size,
                            epochs=args.epochs,
                            lr_head=args.lr_head,
                            lr_backbone=args.lr_backbone,
                            weight_decay=args.weight_decay,
                            freeze_backbone_epochs=args.freeze_backbone_epochs,
                            threshold=args.threshold,
                            seed=args.seed,
                        )
                    ),
                    "class_names": CLASS_NAMES,
                    "best_val_auroc": best_auroc,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_val, p_val = predict_loader(model, val_loader, device)
    y_test, p_test = predict_loader(model, test_loader, device)
    val_metrics = metrics_from_probs(y_val, p_val, args.threshold)
    test_metrics = metrics_from_probs(y_test, p_test, args.threshold)
    print_metrics("Best validation", val_metrics)
    print_metrics("Held-out test", test_metrics)

    outputs = {
        "config": checkpoint["config"],
        "best_val_auroc": checkpoint["best_val_auroc"],
        "validation": val_metrics,
        "test": test_metrics,
        "history": history,
        "train_size": len(train_records),
        "validation_size": len(val_records),
        "test_size": len(test_records),
    }
    (output_dir / "metrics.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    write_predictions(output_dir / "test_predictions.csv", test_records, p_test, args.threshold)

    print(f"\nSaved best checkpoint: {best_path}")
    print(f"Saved metrics: {output_dir / 'metrics.json'}")
    print(f"Saved test predictions: {output_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
