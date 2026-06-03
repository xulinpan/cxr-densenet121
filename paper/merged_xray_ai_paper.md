# Integrated Chest X-Ray Disease Classification

This merged manuscript combines the original PDF paper's RF-Xception-ResNet50V2 COVID-19 X-ray classification content with the newly trained pneumonia classification models.

## Original COVID-19 Results from the PDF

| Model | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: |
| ResNet50V2 | 96.2% | 93.58% | 94.87% |
| Xception | 97.0% | 94.36% | 95.66% |
| ResNet50V2-Xception | 98.2% | 96.65% | 97.42% |
| RF-Xception-ResNet50V2 | 99.2% | 98.21% | 98.71% |

## New Pneumonia DenseNet-121 Result

DenseNet-121 achieved accuracy 0.9283, sensitivity 0.9897, specificity 0.7143, AUROC 0.9511, and AUPRC 0.9834.

# Model Comparison

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | AUPRC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CXR-pretrained DenseNet-121 | 0.9283 | 0.9234 | 0.9897 | 0.7143 | 0.9554 | 0.9511 | 0.9834 | [[80, 32], [4, 386]] |
| ImageNet ResNet-50 | 0.8904 | 0.8886 | 0.9821 | 0.5714 | 0.9330 | 0.9286 | 0.9756 | [[64, 48], [7, 383]] |
| ImageNet EfficientNet-B0 | 0.8705 | 0.8619 | 0.9923 | 0.4464 | 0.9225 | 0.9261 | 0.9744 | [[50, 62], [3, 387]] |
| SVD-SVM | 0.8367 | 0.8392 | 0.9769 | 0.3482 | 0.9028 | 0.8612 |  | [[39, 73], [9, 381]] |

Confusion matrix format is `[[TN, FP], [FN, TP]]`.

## Inference Speed

| Model | Device | Seconds | Images/sec | ms/image |
| --- | --- | ---: | ---: | ---: |
| SVD-SVM | CPU | 1.404 | 357.59 | 2.80 |
| CXR-pretrained DenseNet-121 | GPU | 2.001 | 250.94 | 3.99 |
| ImageNet EfficientNet-B0 | GPU | 3.531 | 142.18 | 7.03 |
| ImageNet ResNet-50 | GPU | 3.533 | 142.10 | 7.04 |

## Key Limitation

The original COVID-19 experiment and the new pneumonia experiment use different datasets and disease labels, so they should be presented as complementary experiments rather than a direct disease-to-disease comparison.
