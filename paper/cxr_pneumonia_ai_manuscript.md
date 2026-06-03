# Chest X-Ray Pneumonia Classification Using a CXR-Pretrained DenseNet-121 Model

## Abstract

**Background:** This study developed and internally validated a chest-X-ray-pretrained DenseNet-121 model for binary classification of normal versus pneumonia chest radiographs.

**Methods:** The original training set contained 5,216 images and the held-out test set contained 502 images. Fifteen percent of the training set was stratified into an internal validation set, yielding 4,434 training images, 782 validation images, and 502 test images. The primary model used TorchXRayVision CXR-pretrained DenseNet-121 weights. Comparators included SVD-SVM, ImageNet ResNet-50, and ImageNet EfficientNet-B0.

**Results:** DenseNet-121 achieved accuracy 0.9283, sensitivity 0.9897, specificity 0.7143, F1 0.9554, AUROC 0.9511, and AUPRC 0.9834. The confusion matrix was [[80, 32], [4, 386]].

**Conclusion:** The CXR-pretrained DenseNet-121 outperformed all comparator models internally, but external validation is required before clinical claims.

## Primary Model 95% Confidence Intervals

| Metric | Point estimate | 95% CI |
| --- | ---: | ---: |
| Accuracy | 0.9283 | 0.9044-0.9502 |
| Precision | 0.9234 | 0.8962-0.9469 |
| Sensitivity | 0.9897 | 0.9794-0.9975 |
| Specificity | 0.7143 | 0.6283-0.7980 |
| F1 | 0.9554 | 0.9399-0.9691 |
| AUROC | 0.9511 | 0.9267-0.9704 |
| AUPRC | 0.9834 | 0.9737-0.9912 |

# Model Comparison

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | AUPRC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CXR-pretrained DenseNet-121 | 0.9283 | 0.9234 | 0.9897 | 0.7143 | 0.9554 | 0.9511 | 0.9834 | [[80, 32], [4, 386]] |
| ImageNet ResNet-50 | 0.8904 | 0.8886 | 0.9821 | 0.5714 | 0.9330 | 0.9286 | 0.9756 | [[64, 48], [7, 383]] |
| ImageNet EfficientNet-B0 | 0.8705 | 0.8619 | 0.9923 | 0.4464 | 0.9225 | 0.9261 | 0.9744 | [[50, 62], [3, 387]] |
| SVD-SVM | 0.8367 | 0.8392 | 0.9769 | 0.3482 | 0.9028 | 0.8612 |  | [[39, 73], [9, 381]] |

Confusion matrix format is `[[TN, FP], [FN, TP]]`.

## Inference Speed

Inference speed was measured on the 502-image held-out test set.

| Model | Device | Seconds | Images/sec | ms/image |
| --- | --- | ---: | ---: | ---: |
| SVD-SVM | CPU | 1.404 | 357.59 | 2.80 |
| CXR-pretrained DenseNet-121 | GPU | 2.001 | 250.94 | 3.99 |
| ImageNet EfficientNet-B0 | GPU | 3.531 | 142.18 | 7.03 |
| ImageNet ResNet-50 | GPU | 3.533 | 142.10 | 7.04 |

DenseNet-121 was fastest overall, processing the full test set in 2.097 seconds on GPU.

## Limitations

- No external validation cohort was evaluated.
- Patient-level identifiers were not available, so patient-level leakage could not be formally excluded.
- The test set contained only 112 normal images, producing uncertainty in specificity.
- Grad-CAM, calibration, and prospective clinical workflow analyses remain future work.

## References

1. Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225, 2017.
2. Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: A library of chest X-ray datasets and models. Proceedings of Machine Learning Research, 2022.
3. Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 2024.
4. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement. BMJ, 2024.
