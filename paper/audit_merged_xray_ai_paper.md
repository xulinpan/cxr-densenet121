# Audit: merged_xray_ai_paper.docx

Audit scope: scientific rigor + factual accuracy of `paper/merged_xray_ai_paper.docx` against training scripts, metrics JSON, and dataset folders. Date: 2026-05-28.

## Summary

The new DenseNet-121 results are **numerically faithful** to `models_cxr_densenet121/metrics.json` and the comparison CSV — accuracies, AUROC, AUPRC, confusion matrix, dataset counts, hyperparameters, and SVD-SVM configuration all match the artifacts on disk. The paper also correctly limits its conclusions ("internally validated only", patient-level leakage not excluded).

Two material errors, several reporting gaps, and several scientific-rigor concerns remain. None invalidates the central finding (CXR-pretrained DenseNet-121 beats ImageNet baselines and SVD-SVM on this test set), but they should be fixed before submission.

## Material errors (fix before submission)

**E1. "Fastest measured model" is false.**
Paper (Abstract & §6): "It was also the fastest measured model, processing 502 test images in 2.097 seconds on GPU."
`model_comparison/model_speed.json`:

| Model | Device | Seconds | Img/sec |
|---|---|---|---|
| SVD-SVM | CPU | **1.404** | 357.6 |
| DenseNet-121 | GPU | 2.001 | 250.9 |
| ResNet-50 | GPU | 3.533 | 142.1 |
| EfficientNet-B0 | GPU | 3.531 | 142.2 |

SVD-SVM is ~30% faster end-to-end than DenseNet-121, just on CPU. Correct claim: "fastest among deep models" or "fastest GPU model."

**E2. The 2.097 s figure is not in the data.**
Actual DenseNet-121 timing in `model_speed.json` is **2.0005 s** (251 img/s). The "2.097 s" value is hard-coded in `generate_merged_paper.py:128` and `generate_paper.py:148–149`, divorced from the JSON the script otherwise loads. Either rerun timing and update, or replace the literal with the value read from `model_speed.json`.

## Reporting gaps

**G1. No citation for the pneumonia dataset.** The folder structure (1,341 NORMAL + 3,875 PNEUMONIA train, 112 + 390 test) is the Kermany et al. 2018 Guangzhou dataset (Cell / Mendeley Data), which has known characteristics relevant to interpreting the results — most importantly, multiple images per patient. The paper introduces the dataset without a citation or version. Add: Kermany DS, et al. "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." *Cell* 172.5 (2018): 1122–1131.

**G2. Test set composition not framed as imbalanced.** The held-out test set is 112 normal vs. 390 pneumonia (22% / 78%) — a base rate far from clinical prevalence and far from balanced. Accuracy and F1 on this set are inflated by the pneumonia majority. Specificity (the weaker metric: 0.714) and the AUROC/AUPRC are the honest discrimination numbers; the abstract should foreground these and de-emphasize accuracy.

**G3. Bootstrap CIs computed but not reported in-text.** `models_cxr_densenet121/analysis/journal_metrics.json` already contains 95% CIs (e.g., specificity 0.628–0.798, AUROC 0.927–0.970). These are exactly what the §5 limitation about an "uncertain specificity estimate" calls for — surface them in §3.2 rather than leaving them in a side-file.

**G4. No threshold-selection discussion.** All metrics are at threshold 0.5. Given the 0.714 specificity and the bootstrap CI's lower bound of 0.628, a threshold tuned on the validation set (optimizing Youden's J or a clinically motivated operating point) is the natural next analysis and would change the headline numbers. The paper lists "threshold optimization" as future work — fine — but should explicitly state that all reported metrics are at the default 0.5 threshold.

**G5. No comparison of validation vs. test gap.** Validation accuracy 0.973 / specificity 0.960 vs. test 0.928 / 0.714 is a large drop, especially on specificity (0.96 → 0.71). This is the most diagnostic signal in the experiment about distribution shift between the held-out test set and the random val split, and it deserves a sentence in the discussion. Likely cause: the official Kermany test set is drawn from a different acquisition cohort than train; the random 15% val split therefore over-estimates real-world performance.

**G6. SVD-SVM is missing AUPRC** in the comparison CSV (and table by extension). The abstract claims DenseNet-121 outperforms SVD-SVM "on … AUPRC" — true relative to the other models, but the SVD-SVM AUPRC was never computed (SVC was instantiated without `probability=True`/`decision_function` post-processing in the comparison script). Either compute it or qualify the claim.

## Scientific rigor concerns

**R1. Validation split not patient-grouped.** `train_cxr_densenet121.py:69` (`stratified_train_val_split`) splits by class only, not by patient. With multiple images per patient in the Kermany dataset, the val AUROC of 0.996 is almost certainly leakage-inflated. This does not contaminate the held-out test set (which is the official Kermany test split, and is the basis for the reported results), but it means the val curve in `metrics.json[history]` should not be cited as evidence of generalization. Paper already flags patient-level leakage as a limitation — strengthen it by acknowledging the val/test gap is consistent with within-patient leakage in the val split.

**R2. The merged paper conflates two different tasks.** The original RF-Xception-ResNet50V2 result (99.2% precision on COVID-19) and the new DenseNet-121 result (92.8% accuracy on pneumonia) are reported side-by-side in the abstract. The paper does note they should "not be interpreted as a direct disease-to-disease comparison" (§4), but the abstract's juxtaposition still invites the comparison. Consider either restructuring as two clearly separated studies under one umbrella, or trimming the abstract to one task and treating the other as background.

**R3. Original COVID-19 numbers are not independently verifiable.** The source PDF reports 99.2% / 98.21% / 98.71% on a 500-image (or "460-image" — the source PDF is internally inconsistent) validation set, with 10-fold CV on only 100 images for the robustness check. Sample sizes this small make those headline numbers unreliable. The merged paper repeats them verbatim and notes only that they were "not rerun locally." For a merged manuscript, either re-derive them or mark the entire §3.1 as "as reported in source."

**R4. No statistical comparison between models.** The paper claims DenseNet-121 "outperformed" three baselines on five metrics, but does not test whether the differences exceed sampling noise. With n=502 and overlapping bootstrap CIs likely (DenseNet AUROC 0.927–0.970 vs. ResNet-50 AUROC ≈0.929), at least some differences are not significant. Add paired bootstrap or DeLong tests.

**R5. Speed comparison is not apples-to-apples.** SVD-SVM is timed on CPU; the three CNNs on CUDA. ResNet-50 and EfficientNet-B0 came in nearly identical (3.53 s) which suggests timing is dominated by data loading rather than forward pass — making the speed numbers more a benchmark of the I/O pipeline than of the models. Either time all models on the same device, or report only relative ranking with an explicit caveat.

## Verified-as-accurate

The following claims were spot-checked against `metrics.json`, `model_comparison.csv`, `svd_svm_metrics.json`, the train/test folders, and the training scripts, and are correct as stated:

- Train (5,216) / val (782) / test (502) sizes; per-class counts; 15% stratified split.
- DenseNet-121 hyperparameters (AdamW, BCE-with-logits, class weighting, batch 16, 10 epochs, lr_head 1e-3, lr_backbone 1e-5, weight_decay 1e-4, freeze 2 epochs, seed 42).
- DenseNet-121 test metrics: accuracy 0.9283, sensitivity 0.9897, specificity 0.7143, F1 0.9554, AUROC 0.9511, AUPRC 0.9834; confusion matrix [[80,32],[4,386]].
- SVD-SVM configuration: 64×64 grayscale, 120 truncated SVD components, standardization, linear kernel, class_weight="balanced", explained variance 0.9016.
- Best-checkpoint selection by validation AUROC.
- Limitations section's coverage of internal-only validation, no patient identifiers, small normal-test n, and absence of Grad-CAM / calibration is appropriate.

## Recommended edits (priority order)

1. Fix E1/E2: rewrite the speed sentence; pull 2.001 s from JSON or drop the literal.
2. Add the Kermany dataset citation (G1).
3. Insert bootstrap 95% CIs in §3.2 and lead with AUROC/AUPRC/specificity in the abstract (G2, G3).
4. Add one sentence in §4 explaining the val→test specificity drop (R1, G5).
5. State explicitly that all metrics are at threshold 0.5 (G4).
6. Add a paired statistical test for the model-comparison claims (R4), or soften "outperformed" to "achieved numerically higher … on this test set."
7. Caveat the speed benchmark (R5).
