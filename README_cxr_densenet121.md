# CXR-Pretrained DenseNet-121 Pneumonia Classifier

This is the stronger deep-learning model for the chest X-ray project. It uses a DenseNet-121 backbone pretrained on chest X-ray datasets through TorchXRayVision, then fine-tunes it for binary classification:

- `NORMAL`
- `PNEUMONIA`

The SVD-SVM model remains useful as the classical baseline.

## Install Dependencies

```powershell
python -m pip install -r requirements_deep.txt
```

## Train

```powershell
python train_cxr_densenet121.py --data-dir . --epochs 10 --batch-size 16
```

Default pretrained weights:

```text
densenet121-res224-all
```

This TorchXRayVision model is pretrained on multiple chest X-ray sources. The first run may download pretrained weights into your user cache.

## Predict One Image

```powershell
python predict_cxr_densenet121.py test\NORMAL\NORMAL2-IM-0199-0001.jpeg
```

## Outputs

```text
models_cxr_densenet121/
  cxr_densenet121_best.pt
  metrics.json
  test_predictions.csv
  preprocess_config.joblib
```

## Analyze Results for a Paper

After training, generate ROC and precision-recall curves plus bootstrap 95% confidence intervals:

```powershell
python analyze_cxr_predictions.py --predictions models_cxr_densenet121\test_predictions.csv
```

This writes:

```text
models_cxr_densenet121/analysis/
  journal_metrics.json
  roc_curve.png
  precision_recall_curve.png
```

## Current Full Training Result

The current saved full model was trained on GPU with:

```powershell
python train_cxr_densenet121.py --data-dir . --epochs 10 --batch-size 16 --output-dir models_cxr_densenet121
```

Held-out test results at threshold `0.5`:

- Accuracy: `0.9283`
- Pneumonia precision: `0.9234`
- Pneumonia sensitivity/recall: `0.9897`
- Normal specificity: `0.7143`
- F1 score: `0.9554`
- AUROC: `0.9511`
- AUPRC: `0.9834`
- Confusion matrix: `[[80, 32], [4, 386]]`

Bootstrap 95% confidence intervals are saved in:

```text
models_cxr_densenet121/analysis/journal_metrics.json
```

## Journal-Oriented Reporting

For a peer-reviewed medical AI paper, report this model alongside:

- SVD-SVM baseline
- AUROC and AUPRC
- Sensitivity, specificity, precision, F1 score
- 95% confidence intervals
- ROC and precision-recall curves
- Grad-CAM examples
- External validation dataset results
- CLAIM 2024 checklist items

The current local dataset can train a strong model, but external validation is still needed before making clinical claims.

## Train Comparison Models

Train ImageNet-pretrained CNN baselines:

```powershell
python train_torchvision_baseline.py --model-name resnet50 --data-dir . --epochs 10 --batch-size 16 --output-dir models_resnet50_imagenet
python train_torchvision_baseline.py --model-name efficientnet_b0 --data-dir . --epochs 10 --batch-size 16 --output-dir models_efficientnet_b0_imagenet
```

Then create the comparison table:

```powershell
python compare_model_results.py
```

Current held-out test comparison:

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CXR-pretrained DenseNet-121 | 0.9283 | 0.9234 | 0.9897 | 0.7143 | 0.9554 | 0.9511 | 0.9834 |
| ImageNet ResNet-50 | 0.8904 | 0.8886 | 0.9821 | 0.5714 | 0.9330 | 0.9286 | 0.9756 |
| ImageNet EfficientNet-B0 | 0.8705 | 0.8619 | 0.9923 | 0.4464 | 0.9225 | 0.9261 | 0.9744 |
| SVD-SVM | 0.8367 | 0.8392 | 0.9769 | 0.3482 | 0.9028 | 0.8612 |  |

Full comparison files:

```text
model_comparison/model_comparison.csv
model_comparison/model_comparison.md
```

Current inference-speed comparison on the 502-image held-out test set:

| Model | Device | Seconds | Images/sec | ms/image |
| --- | --- | ---: | ---: | ---: |
| CXR-pretrained DenseNet-121 | GPU | 2.097 | 239.36 | 4.18 |
| ImageNet EfficientNet-B0 | GPU | 3.684 | 136.26 | 7.34 |
| ImageNet ResNet-50 | GPU | 3.793 | 132.34 | 7.56 |
| SVD-SVM | CPU | 6.151 | 81.61 | 12.25 |

Speed results are saved in:

```text
model_comparison/model_speed.json
```
