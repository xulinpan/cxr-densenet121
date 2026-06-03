# Model Comparison

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | AUPRC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CXR-pretrained DenseNet-121 | 0.9283 | 0.9234 | 0.9897 | 0.7143 | 0.9554 | 0.9511 | 0.9834 | [[80, 32], [4, 386]] |
| ImageNet ResNet-50 | 0.8904 | 0.8886 | 0.9821 | 0.5714 | 0.9330 | 0.9286 | 0.9756 | [[64, 48], [7, 383]] |
| ImageNet EfficientNet-B0 | 0.8705 | 0.8619 | 0.9923 | 0.4464 | 0.9225 | 0.9261 | 0.9744 | [[50, 62], [3, 387]] |
| SVD-SVM | 0.8367 | 0.8392 | 0.9769 | 0.3482 | 0.9028 | 0.8612 |  | [[39, 73], [9, 381]] |

Confusion matrix format is `[[TN, FP], [FN, TP]]`.