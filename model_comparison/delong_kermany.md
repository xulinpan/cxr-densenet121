# DeLong pairwise AUROC comparison on Kermany test set

n = 502 (positives = 390, negatives = 112)

## Per-model AUROC with DeLong SE

| Model | AUROC | 95% CI |
|---|---:|---|
| CXR DenseNet-121 | 0.9511 | [0.9286, 0.9737] |
| ImageNet ResNet-50 | 0.9286 | [0.9016, 0.9557] |
| ImageNet EfficientNet-B0 | 0.9261 | [0.8981, 0.9542] |
| SVD-SVM | 0.8612 | [0.8227, 0.8997] |

## Pairwise tests

| Model A | Model B | AUROC diff | z | p-value | Sig (p<0.05) |
|---|---|---:|---:|---:|---|
| CXR DenseNet-121 | ImageNet ResNet-50 | +0.0225 | +1.777 | 0.07556 | no |
| CXR DenseNet-121 | ImageNet EfficientNet-B0 | +0.0250 | +2.132 | 0.033 | **yes** |
| CXR DenseNet-121 | SVD-SVM | +0.0899 | +4.801 | 1.578e-06 | **yes** |
| ImageNet ResNet-50 | ImageNet EfficientNet-B0 | +0.0025 | +0.245 | 0.8061 | no |
| ImageNet ResNet-50 | SVD-SVM | +0.0675 | +3.644 | 0.0002682 | **yes** |
| ImageNet EfficientNet-B0 | SVD-SVM | +0.0649 | +3.641 | 0.0002717 | **yes** |
