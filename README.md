# Chest X-Ray Pneumonia Detection: DenseNet-121 vs. Baseline Models

**Author:** Xulin Pan · xulinpanias@gmail.com  
**Status:** Manuscript in preparation  
**Dataset:** [Kermany et al. chest X-ray dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (internal) · [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) (external validation, n = 26,684)

---

## Overview

This repository contains the complete research code, trained model outputs, evaluation results, and manuscript source for a study comparing four approaches to binary pneumonia classification from chest radiographs:

| Model | Type | Pretrained on |
|---|---|---|
| **DenseNet-121** | Convolutional neural network | CXR-specific weights (TorchXRayVision) |
| ResNet-50 | Convolutional neural network | ImageNet |
| EfficientNet-B0 | Convolutional neural network | ImageNet |
| SVD-SVM | Classical ML (SVD + support vector machine) | — |

The central contribution is a rigorous statistical comparison — DeLong pairwise AUROC tests, probability calibration, and external validation on a held-out population-scale dataset — rather than a simple train/test split.

---

## Key Results

### Internal validation (Kermany test set, n = 502)

| Model | AUROC | 95% CI | Sensitivity | Specificity | F1 |
|---|---:|---|---:|---:|---:|
| **CXR DenseNet-121** | **0.9511** | [0.929, 0.974] | 0.9897 | 0.7143 | 0.9554 |
| ImageNet ResNet-50 | 0.9286 | [0.902, 0.956] | 0.9821 | 0.5714 | 0.9330 |
| ImageNet EfficientNet-B0 | 0.9261 | [0.898, 0.954] | 0.9923 | 0.4464 | 0.9225 |
| SVD-SVM | 0.8612 | [0.823, 0.900] | 0.9769 | 0.3482 | 0.9028 |

DeLong pairwise tests confirm DenseNet-121 significantly outperforms EfficientNet-B0 (p = 0.033) and SVD-SVM (p < 0.001). The DenseNet-121 vs. ResNet-50 difference did not reach significance (p = 0.076) on this sample size.

### External validation (RSNA, clean subset, n = 14,863)

| Model | AUROC | Sensitivity | Specificity |
|---|---:|---:|---:|
| **CXR DenseNet-121** | **0.9478** | 0.9481 | 0.7366 |
| ImageNet ResNet-50 | 0.8961 | 0.9232 | 0.6359 |
| ImageNet EfficientNet-B0 | 0.8861 | 0.8859 | 0.7271 |
| SVD-SVM | 0.7471 | 0.7786 | 0.6112 |

All pairwise DeLong tests significant at p < 0.001. The CXR-pretrained DenseNet-121 advantage over ImageNet-pretrained models generalizes across populations and acquisition sites.

### Inference speed (502-image test set, GPU)

| Model | ms / image |
|---|---:|
| SVD-SVM (CPU) | 2.80 |
| **CXR DenseNet-121 (GPU)** | **3.99** |
| EfficientNet-B0 (GPU) | 7.03 |
| ResNet-50 (GPU) | 7.04 |

DenseNet-121 is the fastest deep model tested, processing 250 images/second.

---

## Statistical Methods

- **Primary metric:** AUROC with DeLong variance estimation and pairwise z-tests
- **Secondary metrics:** Accuracy, precision, sensitivity, specificity, F1, AUPRC with 95% bootstrap CIs (n = 10,000 resamples)
- **Calibration:** Brier score, expected calibration error (ECE, 10 bins), maximum calibration error (MCE), calibration slope and intercept
- **Reporting standards:** TRIPOD+AI (2024) and CLAIM 2024 checklists

---

## Repository Structure

```
.
├── paper/
│   ├── cxr_pneumonia_ai_manuscript.md      # Main manuscript (Markdown)
│   ├── cxr_pneumonia_ai_manuscript.docx    # Main manuscript (Word)
│   ├── merged_xray_ai_paper.md             # Extended/merged version
│   ├── latex/                              # LaTeX source (main.tex, references.bib)
│   ├── cibm_submission/                    # Journal submission bundle (CIBM)
│   └── rendered/                           # Figures (GradCAM, reliability diagram)
│
├── model_comparison/
│   ├── model_comparison.md                 # Performance table (all models)
│   ├── rsna_metrics.md                     # External validation results
│   ├── delong_kermany.md                   # Pairwise DeLong tests (internal)
│   ├── delong_rsna.json                    # Pairwise DeLong tests (external)
│   └── calibration.md                      # Calibration metrics
│
├── models_cxr_densenet121/                 # DenseNet-121 outputs
│   ├── metrics.json
│   ├── test_predictions.csv
│   └── analysis/                           # ROC, PR curves, journal metrics
│
├── models_resnet50_imagenet/               # ResNet-50 outputs
├── models_efficientnet_b0_imagenet/        # EfficientNet-B0 outputs
├── models_linear_c1/ models_rbf_c1/        # SVM variants
│
├── train_cxr_densenet121.py                # DenseNet-121 training script
├── train_svd_svm.py                        # SVD-SVM training script
├── train_torchvision_baseline.py           # ResNet/EfficientNet training
├── predict_cxr_densenet121.py              # Inference script
├── compute_delong_kermany.py               # DeLong test computation
├── compute_rsna_metrics.py                 # External validation pipeline
├── compute_calibration.py                  # Calibration analysis
├── generate_gradcam.py                     # GradCAM visualization
├── requirements.txt                        # CPU dependencies
└── requirements_deep.txt                   # GPU/deep learning dependencies
```

---

## Reproducibility

```bash
# Install dependencies
pip install -r requirements_deep.txt

# Train DenseNet-121
python train_cxr_densenet121.py

# Evaluate on RSNA external validation set
python compute_rsna_metrics.py

# Run DeLong pairwise tests
python compute_delong_kermany.py

# Generate calibration report
python compute_calibration.py
```

Data must be downloaded separately:
- Kermany dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- RSNA dataset: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge

---

## Limitations

- No prospective clinical validation; results should not be used for clinical decision-making.
- Specificity on the Kermany test set (n = 112 normals) carries wide confidence intervals.
- Calibration degrades substantially on the full RSNA population (mixed normal/non-pneumonia opacity labels), consistent with known label-shift sensitivity of deep models.
- Model weights are excluded from this repository due to file size; contact the author for access.

---

## Citation

If you use this code or results, please cite:

```
Pan, X. (2026). Chest X-Ray Pneumonia Detection: DenseNet-121 vs. Baseline Models.
GitHub repository. https://github.com/xulinpan/cxr-densenet121
```

---

## License

Code: MIT License.  
Data: subject to original dataset licenses (Kermany / RSNA — see respective Kaggle pages).
