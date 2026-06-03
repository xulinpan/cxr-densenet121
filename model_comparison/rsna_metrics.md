# RSNA external validation metrics

## Label scheme: `target_any`  (n=26684, positives=6012, negatives=20672)

| Model | Acc | Prec | Sens | Spec | F1 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| CXR DenseNet-121 | 0.5476 [0.5417, 0.5533] | 0.3265 | 0.9481 [0.9418, 0.9539] | 0.4312 [0.4247, 0.4377] | 0.4857 | 0.8153 [0.8093, 0.8214] | 0.5317 |
| ImageNet ResNet-50 | 0.5180 [0.5119, 0.5242] | 0.3092 | 0.9232 [0.9164, 0.9295] | 0.4001 [0.3934, 0.4069] | 0.4632 | 0.7675 [0.7616, 0.7741] | 0.4489 |
| ImageNet EfficientNet-B0 | 0.5829 [0.5772, 0.5888] | 0.3377 | 0.8859 [0.8777, 0.8934] | 0.4947 [0.4881, 0.5012] | 0.4890 | 0.7627 [0.7567, 0.7688] | 0.4352 |
| SVD-SVM | 0.5410 [0.5351, 0.5471] | 0.3001 | 0.7786 [0.7692, 0.7903] | 0.4719 [0.4649, 0.4787] | 0.4332 | 0.6639 [0.6574, 0.6720] | 0.3159 |

### DeLong pairwise AUROC tests

| Model A | Model B | AUROC diff | z | p-value | Sig (p<0.05) |
|---|---|---:|---:|---:|---|
| CXR DenseNet-121 | ImageNet ResNet-50 | +0.0478 | +16.460 | 0 | **yes** |
| CXR DenseNet-121 | ImageNet EfficientNet-B0 | +0.0526 | +20.070 | 0 | **yes** |
| CXR DenseNet-121 | SVD-SVM | +0.1514 | +35.815 | 0 | **yes** |
| ImageNet ResNet-50 | ImageNet EfficientNet-B0 | +0.0049 | +1.737 | 0.0823 | no |
| ImageNet ResNet-50 | SVD-SVM | +0.1037 | +24.617 | 0 | **yes** |
| ImageNet EfficientNet-B0 | SVD-SVM | +0.0988 | +23.116 | 0 | **yes** |

## Label scheme: `clean`  (n=14863, positives=6012, negatives=8851)

| Model | Acc | Prec | Sens | Spec | F1 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| CXR DenseNet-121 | 0.8222 [0.8159, 0.8279] | 0.7097 | 0.9481 [0.9418, 0.9530] | 0.7366 [0.7278, 0.7456] | 0.8118 | 0.9478 [0.9440, 0.9513] | 0.9359 |
| ImageNet ResNet-50 | 0.7521 [0.7455, 0.7587] | 0.6326 | 0.9232 [0.9167, 0.9299] | 0.6359 [0.6268, 0.6449] | 0.7508 | 0.8961 [0.8908, 0.9015] | 0.8590 |
| ImageNet EfficientNet-B0 | 0.7914 [0.7852, 0.7979] | 0.6880 | 0.8859 [0.8784, 0.8938] | 0.7271 [0.7182, 0.7367] | 0.7745 | 0.8861 [0.8814, 0.8918] | 0.8296 |
| SVD-SVM | 0.6789 [0.6711, 0.6873] | 0.5763 | 0.7786 [0.7680, 0.7898] | 0.6112 [0.6004, 0.6221] | 0.6624 | 0.7471 [0.7388, 0.7555] | 0.5962 |

### DeLong pairwise AUROC tests

| Model A | Model B | AUROC diff | z | p-value | Sig (p<0.05) |
|---|---|---:|---:|---:|---|
| CXR DenseNet-121 | ImageNet ResNet-50 | +0.0516 | +22.350 | 0 | **yes** |
| CXR DenseNet-121 | ImageNet EfficientNet-B0 | +0.0617 | +29.204 | 0 | **yes** |
| CXR DenseNet-121 | SVD-SVM | +0.2006 | +47.938 | 0 | **yes** |
| ImageNet ResNet-50 | ImageNet EfficientNet-B0 | +0.0100 | +4.295 | 1.744e-05 | **yes** |
| ImageNet ResNet-50 | SVD-SVM | +0.1490 | +34.324 | 0 | **yes** |
| ImageNet EfficientNet-B0 | SVD-SVM | +0.1390 | +31.628 | 0 | **yes** |

