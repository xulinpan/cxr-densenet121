from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from PIL import Image


def load_image(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("L")
        img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr.reshape(1, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict NORMAL or PNEUMONIA for one chest X-ray image.")
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--model-path", type=Path, default=Path("models/svd_svm_chest_xray.joblib"))
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    model = bundle["model"]
    class_names = bundle["class_names"]
    image_size = int(bundle["image_size"])

    x = load_image(args.image_path, image_size)
    label = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]

    print(f"Prediction: {class_names[label]}")
    for class_name, probability in zip(class_names, probabilities):
        print(f"{class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()
