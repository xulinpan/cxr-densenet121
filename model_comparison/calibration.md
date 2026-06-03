# Calibration metrics on Kermany and RSNA

## Kermany internal

| Model | n | Brier | ECE (10-bin) | MCE | Cal. intercept | Cal. slope |
|---|---:|---:|---:|---:|---:|---:|
| CXR DenseNet-121 | 502 | 0.0626 | 0.0528 | 0.2529 | -0.896 | 0.839 |
| ImageNet ResNet-50 | 502 | 0.0994 | 0.0973 | 0.5540 | -0.839 | 0.355 |
| ImageNet EfficientNet-B0 | 502 | 0.1171 | 0.1172 | 0.6419 | -1.493 | 0.399 |

## RSNA external (target_any)

| Model | n | Brier | ECE (10-bin) | MCE | Cal. intercept | Cal. slope |
|---|---:|---:|---:|---:|---:|---:|
| CXR DenseNet-121 | 26684 | 0.3946 | 0.4271 | 0.7032 | -2.428 | 0.336 |
| ImageNet ResNet-50 | 26684 | 0.4114 | 0.4430 | 0.6907 | -2.044 | 0.241 |
| ImageNet EfficientNet-B0 | 26684 | 0.3771 | 0.3864 | 0.6498 | -1.917 | 0.157 |

## RSNA external (clean)

| Model | n | Brier | ECE (10-bin) | MCE | Cal. intercept | Cal. slope |
|---|---:|---:|---:|---:|---:|---:|
| CXR DenseNet-121 | 14863 | 0.1396 | 0.1467 | 0.5071 | -1.702 | 0.645 |
| ImageNet ResNet-50 | 14863 | 0.1924 | 0.1984 | 0.5142 | -1.396 | 0.481 |
| ImageNet EfficientNet-B0 | 14863 | 0.1786 | 0.1606 | 0.4324 | -1.072 | 0.278 |

