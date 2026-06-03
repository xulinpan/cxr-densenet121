# Chest X-ray SVD + SVM Classifier

This project trains a binary classifier for:

- `NORMAL`
- `PNEUMONIA`

The expected dataset layout is:

```text
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

## Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Train the model

```powershell
python train_svd_svm.py --data-dir . --image-size 64 --svd-components 120 --kernel linear --c-value 1
```

The pipeline is:

1. Convert X-ray images to grayscale.
2. Resize each image to `64 x 64`.
3. Flatten the image into pixel features.
4. Standardize the features.
5. Reduce dimensions with `TruncatedSVD`.
6. Train an RBF-kernel SVM with balanced class weights.

Outputs are saved to:

```text
models/svd_svm_chest_xray.joblib
models/svd_svm_metrics.json
```

The current saved model was trained with `--kernel linear --c-value 1`. On the provided test set it reached:

- Accuracy: `0.8367`
- Precision for pneumonia: `0.8392`
- Recall for pneumonia: `0.9769`
- F1 score for pneumonia: `0.9028`
- ROC AUC: `0.8612`

## Predict one image

```powershell
python predict_chest_xray.py test\NORMAL\IM-0001-0001.jpeg
```

## Useful experiments

Try changing SVD components:

```powershell
python train_svd_svm.py --svd-components 50
python train_svd_svm.py --svd-components 200
```

Try a larger image size if training is still fast:

```powershell
python train_svd_svm.py --image-size 96 --svd-components 200
```

Try a linear SVM:

```powershell
python train_svd_svm.py --kernel linear --c-value 1
```
