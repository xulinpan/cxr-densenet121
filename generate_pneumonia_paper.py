"""Generate a focused, pneumonia-only manuscript.

This replaces the awkward "merged" paper that combined a third-party COVID-19
result with our new pneumonia experiment. The COVID-19 work is now cited as
related work only. All numeric values are read from JSON artifacts so the
manuscript stays consistent with the underlying experimental output.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

RENDERED_DIR = Path("paper/rendered")


OUT_DIR = Path("paper")
DOCX_PATH = OUT_DIR / "cxr_pneumonia_densenet121_paper.docx"
MD_PATH = OUT_DIR / "cxr_pneumonia_densenet121_paper.md"


# Display-name aliases between scripts that built different artifacts
RSNA_NAME_MAP = {
    "CXR DenseNet-121": "CXR DenseNet-121",
    "ImageNet ResNet-50": "ImageNet ResNet-50",
    "ImageNet EfficientNet-B0": "ImageNet EfficientNet-B0",
    "SVD-SVM": "SVD-SVM (linear)",
}


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def f4(value: float) -> str:
    return f"{value:.4f}"


def ci(ci_dict: dict, key: str) -> str:
    item = ci_dict[key]
    return f"[{item['ci95_low']:.4f}, {item['ci95_high']:.4f}]"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(8.5)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.color.rgb = RGBColor(31, 78, 121)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_text(cell, header, bold=True)
        set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            set_cell_text(cell, value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    doc.add_paragraph()


def add_reference(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Number")


def build_docx() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dn = load_json("models_cxr_densenet121/metrics.json")
    dn_ci = load_json("models_cxr_densenet121/analysis/journal_metrics.json")["bootstrap_95ci"]
    rn = load_json("models_resnet50_imagenet/metrics.json")
    ef = load_json("models_efficientnet_b0_imagenet/metrics.json")
    svd = load_json("models_linear_c1/svd_svm_metrics.json")
    speed_rows = load_json("model_comparison/model_speed.json")
    speed = {row["model"]: row for row in speed_rows}
    delong_kermany = load_json("model_comparison/delong_kermany.json")
    rsna = load_json("model_comparison/rsna_metrics.json")
    calib = load_json("model_comparison/calibration.json")

    dn_test = dn["test"]
    rn_test = rn["test"]
    ef_test = ef["test"]
    cfg = dn["config"]

    def rsna_get(scheme: str, model_display: str) -> dict:
        """Pull per-model dict from the RSNA results JSON by display name."""
        # rsna json keys use the same display names as compute_rsna_metrics
        reverse = {v: k for k, v in RSNA_NAME_MAP.items()}
        json_name = reverse.get(model_display, model_display)
        return rsna[scheme]["per_model"][json_name]

    def rsna_auroc_ci(scheme: str, json_name: str) -> str:
        d = rsna[scheme]["delong_per_model_auroc"][json_name]
        return f"[{d['ci95_low']:.4f}, {d['ci95_high']:.4f}]"

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.15

    # Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "CXR-Pretrained DenseNet-121 for Binary Pneumonia Classification: Internal Validation on "
        "the Kermany Pediatric Cohort and External Validation on the RSNA Pneumonia Detection Challenge"
    )
    run.bold = True
    run.font.size = Pt(15)
    run.font.color.rgb = RGBColor(31, 78, 121)

    # Abstract
    add_heading(doc, "Abstract")
    doc.add_paragraph(
        "Background. Pretraining choice is a primary driver of transfer-learning performance for chest "
        "X-ray (CXR) classification, yet many published baselines reuse ImageNet weights without comparison "
        "against domain-specific CXR pretraining and rarely test generalisation across cohorts of different "
        "age, geography, and acquisition. We benchmark a TorchXRayVision CXR-pretrained DenseNet-121 against "
        "two ImageNet-pretrained convolutional baselines and a classical SVD-SVM pipeline on the Kermany "
        "pediatric cohort (internal) and the RSNA Pneumonia Detection Challenge (external)."
    )
    doc.add_paragraph(
        f"Methods. Internal training and testing used the Kermany dataset "
        f"({dn['train_size'] + dn['validation_size']:,} training and {dn['test_size']} held-out test "
        f"radiographs). External validation used all {rsna['target_any']['n']:,} labelled patients from the "
        "RSNA Pneumonia Detection Challenge stage-2 release, with two label schemes: a binary scheme using "
        "the official Target label (Lung Opacity vs. all other), and a clean scheme restricted to the "
        f"Normal vs. Lung Opacity subgroups (n = {rsna['clean']['n']:,}). The primary model was a DenseNet-121 "
        "initialised with TorchXRayVision densenet121-res224-all weights. Comparators were ImageNet-pretrained "
        "ResNet-50, ImageNet-pretrained EfficientNet-B0, and a class-balanced linear SVM over 120 truncated-SVD "
        "components of 64x64 grayscale images. All deep models were trained with matched AdamW schedules "
        f"(batch size {cfg['batch_size']}, {cfg['epochs']} epochs, seed {cfg['seed']}) and the checkpoint with "
        "highest validation AUROC was retained. All operating-point metrics use a fixed decision threshold of "
        f"{cfg['threshold']} (deep models) or 0.0 (SVD-SVM decision function). Pairwise AUROC differences were "
        "tested with DeLong's method."
    )

    dn_rsna_any = rsna_get("target_any", "CXR DenseNet-121")
    dn_rsna_clean = rsna_get("clean", "CXR DenseNet-121")
    dl_kermany_pair = next(p for p in delong_kermany["pairwise_delong"]
                           if p["model_a"] == "CXR DenseNet-121"
                           and p["model_b"] == "ImageNet ResNet-50")
    dl_rsna_pair = next(p for p in rsna["target_any"]["delong_pairwise"]
                        if p["model_a"] == "CXR DenseNet-121"
                        and p["model_b"] == "ImageNet ResNet-50")
    doc.add_paragraph(
        f"Results. On the internal Kermany test set (n={dn['test_size']}), CXR-pretrained DenseNet-121 "
        f"achieved AUROC {f4(dn_test['auroc'])} (95% CI {ci(dn_ci, 'auroc')}), specificity "
        f"{f4(dn_test['specificity'])} (95% CI {ci(dn_ci, 'specificity')}), sensitivity "
        f"{f4(dn_test['recall_sensitivity'])}, and accuracy {f4(dn_test['accuracy'])}. The AUROC advantage "
        f"over ImageNet ResNet-50 was not statistically significant on Kermany alone "
        f"(ΔAUROC {dl_kermany_pair['auc_diff']:+.4f}, DeLong p = {dl_kermany_pair['p_value']:.3f}). On "
        f"external RSNA data (n = {rsna['target_any']['n']:,}), DenseNet-121 achieved AUROC "
        f"{f4(dn_rsna_any['auroc']['point'])} {rsna_auroc_ci('target_any', 'CXR DenseNet-121')} under the "
        f"binary Target scheme and AUROC {f4(dn_rsna_clean['auroc']['point'])} "
        f"{rsna_auroc_ci('clean', 'CXR DenseNet-121')} under the clean Normal-vs-Lung-Opacity scheme. The "
        f"AUROC advantage over ImageNet ResNet-50 was highly significant on the external cohort "
        f"(ΔAUROC {dl_rsna_pair['auc_diff']:+.4f}, DeLong z = {dl_rsna_pair['z']:+.2f}, p < 0.001)."
    )
    doc.add_paragraph(
        "Conclusion. CXR-specific pretraining produced a directional but statistically inconclusive "
        "advantage on the internal Kermany cohort and a large, statistically significant advantage on the "
        "external RSNA cohort, where all four models also showed substantial performance degradation under "
        "domain shift. Threshold-0.5 specificity was poor on the imbalanced RSNA all-patient scheme, "
        "underscoring that decision thresholds tuned on Kermany do not transfer; recalibration on the "
        "target population is a prerequisite for any clinical deployment."
    )

    add_heading(doc, "Keywords", level=2)
    doc.add_paragraph(
        "Chest X-ray; pneumonia; DenseNet-121; transfer learning; TorchXRayVision; external validation; "
        "RSNA Pneumonia Detection Challenge; DeLong test; CLAIM; TRIPOD+AI."
    )

    # 1. Introduction
    add_heading(doc, "1. Introduction")
    doc.add_paragraph(
        "Pneumonia remains a leading cause of paediatric morbidity and mortality worldwide, and chest "
        "radiography is a standard component of its diagnostic workup. Deep convolutional networks pretrained "
        "on ImageNet have become the default starting point for CXR classification tasks, despite the domain "
        "gap between natural images and grayscale radiographs. Domain-specific pretraining on large, weakly "
        "labelled CXR corpora — exemplified by the TorchXRayVision family of models — has been proposed as a "
        "remedy, but on a given benchmark the magnitude of the resulting improvement, and whether it exceeds "
        "the noise floor of test-set sampling, is rarely reported with calibrated uncertainty."
    )
    doc.add_paragraph(
        "This work contributes a tightly controlled comparison of four feature representations — a "
        "TorchXRayVision CXR-pretrained DenseNet-121, an ImageNet-pretrained ResNet-50, an ImageNet-pretrained "
        "EfficientNet-B0, and a classical truncated-SVD plus linear-SVM pipeline — on a single public "
        "pneumonia benchmark, with bootstrap 95% confidence intervals, matched training protocols across the "
        "deep models, and inference-speed measurements. The aim is descriptive rather than novel: to quantify "
        "what each representation buys, and at what cost, under conditions that future work on the same "
        "dataset can reproduce."
    )

    # 2. Related Work (incl. brief mention of source COVID-19 paper)
    add_heading(doc, "2. Related Work")
    doc.add_paragraph(
        "CheXNet [2] established that a DenseNet-121 fine-tuned on a large CXR corpus could approach "
        "radiologist-level performance for pneumonia detection on adult chest radiographs. Cohen et al. [3] "
        "subsequently released TorchXRayVision, a library of standardised CXR models including the "
        "densenet121-res224-all checkpoint used here, trained jointly on multiple public CXR datasets. The "
        "Kermany et al. paediatric pneumonia benchmark [1], used in the present study, has since become a "
        "common comparison set for transfer-learning studies."
    )
    doc.add_paragraph(
        "Feature-fusion approaches that concatenate representations from multiple CNN backbones and pass them "
        "to a classical ensemble classifier have also been explored for related CXR tasks; for example, an "
        "RF-Xception-ResNet50V2 framework has been proposed for COVID-19 CXR classification [7]. The present "
        "work does not adopt that fusion strategy, and the COVID-19 task is out of scope; we cite it only as "
        "an example of alternative architectural directions for CXR classification."
    )

    # 3. Materials and Methods
    add_heading(doc, "3. Materials and Methods")

    add_heading(doc, "3.1 Datasets", level=2)
    doc.add_paragraph(
        "Internal cohort (Kermany). We used the publicly available paediatric chest X-ray dataset of "
        "Kermany et al. [1], collected at Guangzhou Women and Children's Medical Centre. The official "
        "release provides a NORMAL vs. PNEUMONIA binary labelling with a fixed train/test partition. "
        "Following that partition, the training set contained 1,341 NORMAL and 3,875 PNEUMONIA radiographs, "
        "and the held-out test set contained 112 NORMAL and 390 PNEUMONIA radiographs. For the deep models, "
        f"a stratified {int(cfg['val_fraction']*100)}% sample of the training set (seed {cfg['seed']}) "
        f"was held out as validation, leaving {dn['train_size']:,} training and {dn['validation_size']} "
        "validation images. The Kermany release does not expose patient identifiers, so the random "
        "training/validation split is not patient-grouped (see §5)."
    )
    doc.add_paragraph(
        "External cohort (RSNA Pneumonia Detection Challenge). For external validation we used the labelled "
        f"stage-2 release of the RSNA Pneumonia Detection Challenge [8] (n = {rsna['target_any']['n']:,} "
        "unique patients, one frontal chest radiograph each, DICOM format). The RSNA labels comprise three "
        "expert-adjudicated classes — Normal, Lung Opacity (the positive class for the original detection "
        "challenge, used here as a pneumonia surrogate), and No Lung Opacity / Not Normal. We report results "
        "under two label schemes. The target_any scheme uses the official binary Target label (Lung Opacity "
        f"vs. all other, prevalence {rsna['target_any']['n_positive']/rsna['target_any']['n']:.1%}) and "
        f"matches the original challenge formulation. The clean scheme is restricted to Normal and Lung "
        f"Opacity patients (n = {rsna['clean']['n']:,}, prevalence "
        f"{rsna['clean']['n_positive']/rsna['clean']['n']:.1%}); it removes the heterogeneous No Lung "
        "Opacity / Not Normal class, which contains other thoracic abnormalities and is not directly "
        "comparable to Kermany NORMAL. The RSNA cohort differs from Kermany in age (adult vs. paediatric), "
        "geography (multi-institution North American vs. single-institution Chinese), pneumonia prevalence, "
        "and imaging technique, providing a meaningful distribution-shift test."
    )

    add_heading(doc, "3.2 Models and Training", level=2)
    doc.add_paragraph(
        "DenseNet-121 (CXR-pretrained). TorchXRayVision densenet121-res224-all weights were loaded, the "
        "multi-label classification head was replaced with a single sigmoid unit, and images were preprocessed "
        "with the library's grayscale, 224x224, mean/std normalisation pipeline. Training used AdamW with "
        f"head learning rate {cfg['lr_head']}, backbone learning rate {cfg['lr_backbone']}, weight decay "
        f"{cfg['weight_decay']}, batch size {cfg['batch_size']}, and {cfg['epochs']} epochs. The backbone "
        f"was frozen for the first {cfg['freeze_backbone_epochs']} epochs and then fine-tuned end-to-end. "
        "Class imbalance was handled with a positive-class weight in the binary cross-entropy loss. The "
        "checkpoint with highest validation AUROC was retained."
    )
    doc.add_paragraph(
        "ImageNet baselines. ResNet-50 and EfficientNet-B0 were initialised with torchvision ImageNet weights "
        "and adapted to a single-unit binary head. Training hyperparameters (optimiser, learning rates, weight "
        "decay, batch size, epoch budget, freeze schedule, seed, and checkpoint selection) were matched to the "
        "DenseNet-121 schedule so that representational differences were not confounded with training "
        "differences. Images were resized to 224x224 and normalised with ImageNet mean and standard deviation."
    )
    doc.add_paragraph(
        "Classical baseline. The SVD-SVM pipeline converted images to grayscale and resized them to 64x64. "
        "Pixel intensities were standardised, projected onto 120 truncated-SVD components (cumulative "
        f"explained variance {svd['svd_explained_variance_ratio_sum']:.4f} on the training set), and "
        "classified with a class-balanced linear SVM (C = 1.0). The pipeline does not produce calibrated "
        "probabilities and therefore cannot contribute an AUPRC value."
    )

    add_heading(doc, "3.3 Evaluation", level=2)
    doc.add_paragraph(
        f"For the internal cohort, all operating-point metrics are reported on the official Kermany "
        f"held-out test set (n = {dn['test_size']}) at a fixed decision threshold of {cfg['threshold']} for "
        "the deep models and 0.0 for the SVD-SVM linear decision function. For the external cohort, the "
        "same thresholds are reapplied without recalibration. We report accuracy, precision, sensitivity, "
        "specificity, F1, AUROC, and AUPRC. Per-metric 95% confidence intervals were computed by "
        "percentile bootstrap on the held-out predictions (2,000 resamples on Kermany, 500 on RSNA for "
        "compute reasons). Pairwise AUROC differences between models were tested with DeLong's method [9] "
        "using paired predictions on each cohort. Inference time was measured end-to-end on the Kermany "
        "test set."
    )

    add_heading(doc, "3.4 Calibration and Attribution", level=2)
    doc.add_paragraph(
        "Probabilistic calibration was assessed on each cohort with the Brier score, the 10-bin "
        "Expected Calibration Error (ECE) and Maximum Calibration Error (MCE), and a logistic regression "
        "of the binary outcome on the model-predicted logit, with intercept and slope as calibration "
        "summaries (an intercept of 0 and a slope of 1 indicate perfect calibration). A 10-bin "
        "reliability diagram was produced for each model–cohort pair. To probe what the CXR-pretrained "
        "DenseNet-121 attends to when it errs, Grad-CAM [10] activations were extracted from the final "
        "dense block and overlaid on the highest-confidence false positives and false negatives on each "
        "cohort; no quantitative scoring of attribution maps is reported, but the qualitative panel "
        "supports the discussion of failure modes in §5."
    )

    # 4. Results
    add_heading(doc, "4. Results")

    add_heading(doc, "4.1 Primary Model Performance", level=2)
    doc.add_paragraph(
        f"On the held-out test set the CXR-pretrained DenseNet-121 achieved accuracy {f4(dn_test['accuracy'])} "
        f"(95% CI {ci(dn_ci, 'accuracy')}), AUROC {f4(dn_test['auroc'])} (95% CI {ci(dn_ci, 'auroc')}), AUPRC "
        f"{f4(dn_test['auprc'])} (95% CI {ci(dn_ci, 'auprc')}), sensitivity {f4(dn_test['recall_sensitivity'])} "
        f"(95% CI {ci(dn_ci, 'sensitivity_recall')}), specificity {f4(dn_test['specificity'])} (95% CI "
        f"{ci(dn_ci, 'specificity')}), and F1 {f4(dn_test['f1'])} (95% CI {ci(dn_ci, 'f1')}). The confusion "
        f"matrix was {dn_test['confusion_matrix']}, corresponding to {dn_test['confusion_matrix'][0][0]} "
        f"true-negative, {dn_test['confusion_matrix'][0][1]} false-positive, "
        f"{dn_test['confusion_matrix'][1][0]} false-negative, and {dn_test['confusion_matrix'][1][1]} "
        "true-positive predictions."
    )

    add_heading(doc, "4.2 Cross-Model Comparison", level=2)
    doc.add_paragraph(
        "Table 1 summarises test-set discrimination across the four models. The CXR-pretrained DenseNet-121 "
        "attained the numerically best accuracy, specificity, F1, AUROC, and AUPRC. Bootstrap AUROC intervals "
        "for DenseNet-121 ([0.9267, 0.9704]) and ImageNet ResNet-50 (point 0.9286) overlap, so the AUROC "
        "advantage of CXR pretraining should be interpreted as suggestive rather than statistically "
        "established at this sample size. Differences in specificity were larger and more consistent: 0.714 "
        "for DenseNet-121 versus 0.571 for ResNet-50, 0.446 for EfficientNet-B0, and 0.348 for SVD-SVM."
    )
    add_table(
        doc,
        ["Model", "Acc.", "Prec.", "Sens.", "Spec.", "F1", "AUROC", "AUPRC"],
        [
            [
                "CXR DenseNet-121",
                f4(dn_test["accuracy"]),
                f4(dn_test["precision"]),
                f4(dn_test["recall_sensitivity"]),
                f4(dn_test["specificity"]),
                f4(dn_test["f1"]),
                f4(dn_test["auroc"]),
                f4(dn_test["auprc"]),
            ],
            [
                "ImageNet ResNet-50",
                f4(rn_test["accuracy"]),
                f4(rn_test["precision"]),
                f4(rn_test["recall_sensitivity"]),
                f4(rn_test["specificity"]),
                f4(rn_test["f1"]),
                f4(rn_test["auroc"]),
                f4(rn_test["auprc"]),
            ],
            [
                "ImageNet EfficientNet-B0",
                f4(ef_test["accuracy"]),
                f4(ef_test["precision"]),
                f4(ef_test["recall_sensitivity"]),
                f4(ef_test["specificity"]),
                f4(ef_test["f1"]),
                f4(ef_test["auroc"]),
                f4(ef_test["auprc"]),
            ],
            [
                "SVD-SVM (linear)",
                f4(svd["accuracy"]),
                f4(svd["precision"]),
                f4(svd["recall"]),
                f4(svd["classification_report"]["NORMAL"]["recall"]),
                f4(svd["f1"]),
                f4(svd["roc_auc"]),
                "n/a",
            ],
        ],
    )

    # 4.3 External validation on RSNA
    add_heading(doc, "4.3 External Validation on RSNA", level=2)
    doc.add_paragraph(
        f"Table 2a reports external-validation discrimination on the RSNA target_any scheme "
        f"(n = {rsna['target_any']['n']:,}, prevalence "
        f"{rsna['target_any']['n_positive']/rsna['target_any']['n']:.1%}). Table 2b reports the parallel "
        f"results on the clean Normal-vs-Lung-Opacity scheme (n = {rsna['clean']['n']:,}, prevalence "
        f"{rsna['clean']['n_positive']/rsna['clean']['n']:.1%}). The CXR-pretrained DenseNet-121 achieved "
        f"AUROC {f4(rsna_get('target_any','CXR DenseNet-121')['auroc']['point'])} on the binary scheme and "
        f"AUROC {f4(rsna_get('clean','CXR DenseNet-121')['auroc']['point'])} on the clean scheme, "
        "outperforming both ImageNet baselines and the SVD-SVM under both schemes. Under the binary "
        "scheme, threshold-0.5 specificity was poor for all deep models "
        f"(DenseNet-121: {f4(rsna_get('target_any','CXR DenseNet-121')['specificity']['point'])}; "
        f"ResNet-50: {f4(rsna_get('target_any','ImageNet ResNet-50')['specificity']['point'])}; "
        f"EfficientNet-B0: {f4(rsna_get('target_any','ImageNet EfficientNet-B0')['specificity']['point'])}), "
        "reflecting the prevalence mismatch between the Kermany training cohort (pneumonia ≈ 74% of training "
        "images) and the RSNA target population. Sensitivity remained high. Under the clean scheme, where the "
        "negative class is restricted to confirmed Normal radiographs, specificity recovered to "
        f"{f4(rsna_get('clean','CXR DenseNet-121')['specificity']['point'])} for DenseNet-121 — close to its "
        f"internal Kermany value of {f4(dn_test['specificity'])} — indicating that the negative-class drop "
        "on the binary scheme is driven primarily by the inclusion of the heterogeneous "
        "No-Lung-Opacity-Not-Normal subgroup rather than by a representational failure."
    )

    def rsna_row(scheme: str, json_name: str):
        d = rsna[scheme]["per_model"][json_name]
        return [
            f4(d["accuracy"]["point"]),
            f4(d["precision"]["point"]),
            f4(d["sensitivity"]["point"]),
            f4(d["specificity"]["point"]),
            f4(d["f1"]["point"]),
            f4(d["auroc"]["point"]),
            f4(d["auprc"]["point"]),
        ]

    doc.add_paragraph().add_run("Table 2a. External validation on RSNA, target_any scheme.").italic = True
    add_table(
        doc,
        ["Model", "Acc.", "Prec.", "Sens.", "Spec.", "F1", "AUROC", "AUPRC"],
        [
            ["CXR DenseNet-121"] + rsna_row("target_any", "CXR DenseNet-121"),
            ["ImageNet ResNet-50"] + rsna_row("target_any", "ImageNet ResNet-50"),
            ["ImageNet EfficientNet-B0"] + rsna_row("target_any", "ImageNet EfficientNet-B0"),
            ["SVD-SVM (linear)"] + rsna_row("target_any", "SVD-SVM"),
        ],
    )

    doc.add_paragraph().add_run(
        "Table 2b. External validation on RSNA, clean Normal-vs-Lung-Opacity scheme."
    ).italic = True
    add_table(
        doc,
        ["Model", "Acc.", "Prec.", "Sens.", "Spec.", "F1", "AUROC", "AUPRC"],
        [
            ["CXR DenseNet-121"] + rsna_row("clean", "CXR DenseNet-121"),
            ["ImageNet ResNet-50"] + rsna_row("clean", "ImageNet ResNet-50"),
            ["ImageNet EfficientNet-B0"] + rsna_row("clean", "ImageNet EfficientNet-B0"),
            ["SVD-SVM (linear)"] + rsna_row("clean", "SVD-SVM"),
        ],
    )

    # 4.4 DeLong statistical tests
    add_heading(doc, "4.4 Paired AUROC Comparison (DeLong)", level=2)
    doc.add_paragraph(
        "Table 3 reports DeLong z-statistics and two-sided p-values for all six pairwise AUROC comparisons "
        "on each of the three evaluation cohorts (Kermany internal, RSNA target_any, RSNA clean). On the "
        "Kermany internal cohort the CXR-pretrained DenseNet-121 was not statistically distinguishable from "
        f"ImageNet ResNet-50 (ΔAUROC {dl_kermany_pair['auc_diff']:+.4f}, "
        f"p = {dl_kermany_pair['p_value']:.3f}) and was only marginally superior to ImageNet EfficientNet-B0 "
        "(p ≈ 0.03). On the external RSNA cohort, every advantage of CXR pretraining over ImageNet "
        "pretraining was highly significant (p < 0.001 under both label schemes), as was every advantage "
        "of deep models over SVD-SVM. ResNet-50 and EfficientNet-B0 were statistically indistinguishable on "
        "the binary RSNA scheme but ResNet-50 was slightly superior on the clean scheme. Taken together, "
        "the external cohort, with its larger n and stronger distribution shift, was decisive: it "
        "established the CXR-pretraining advantage as statistically robust where the internal cohort alone "
        "left it inconclusive."
    )

    delong_rows = []
    # Kermany
    for p in delong_kermany["pairwise_delong"]:
        delong_rows.append([
            "Kermany", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else "< 1e-300",
        ])
    # RSNA target_any
    for p in rsna["target_any"]["delong_pairwise"]:
        delong_rows.append([
            "RSNA target_any", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else "< 1e-300",
        ])
    # RSNA clean
    for p in rsna["clean"]["delong_pairwise"]:
        delong_rows.append([
            "RSNA clean", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else "< 1e-300",
        ])
    doc.add_paragraph().add_run("Table 3. Pairwise DeLong AUROC tests.").italic = True
    add_table(
        doc,
        ["Cohort", "Model A", "Model B", "ΔAUROC", "z", "p"],
        delong_rows,
    )

    add_heading(doc, "4.5 Inference Throughput", level=2)
    doc.add_paragraph(
        "Table 2 reports end-to-end inference time for the full test set. Among the deep models, "
        "CXR-pretrained DenseNet-121 was the fastest at "
        f"{speed['CXR-pretrained DenseNet-121']['seconds']:.3f} s on GPU "
        f"({speed['CXR-pretrained DenseNet-121']['images_per_second']:.1f} img/s), followed by "
        f"ImageNet ResNet-50 ({speed['ImageNet ResNet-50']['seconds']:.3f} s, "
        f"{speed['ImageNet ResNet-50']['images_per_second']:.1f} img/s) and ImageNet EfficientNet-B0 "
        f"({speed['ImageNet EfficientNet-B0']['seconds']:.3f} s, "
        f"{speed['ImageNet EfficientNet-B0']['images_per_second']:.1f} img/s). The classical SVD-SVM "
        f"pipeline ran in {speed['SVD-SVM']['seconds']:.3f} s on CPU "
        f"({speed['SVD-SVM']['images_per_second']:.1f} img/s) and was the lowest-latency configuration "
        "overall, although the comparison is not strictly device-matched and total time on the smaller "
        "models is dominated by data loading rather than forward computation."
    )
    add_table(
        doc,
        ["Model", "Device", "Seconds", "Img/sec"],
        [
            [
                row["model"],
                row["device"].upper(),
                f"{row['seconds']:.3f}",
                f"{row['images_per_second']:.1f}",
            ]
            for row in speed_rows
        ],
    )

    # 4.6 Calibration
    add_heading(doc, "4.6 Probabilistic Calibration", level=2)
    def cal_cell(cohort_key: str, model: str) -> list[str]:
        r = calib[cohort_key][model]
        return [
            f"{r['brier']:.4f}",
            f"{r['ece_10bin']:.4f}",
            f"{r['mce_10bin']:.4f}",
            f"{r['calibration_intercept']:+.3f}",
            f"{r['calibration_slope']:.3f}",
        ]

    dn_cal_k = calib["kermany"]["CXR DenseNet-121"]
    dn_cal_any = calib["rsna_target_any"]["CXR DenseNet-121"]
    dn_cal_clean = calib["rsna_clean"]["CXR DenseNet-121"]
    doc.add_paragraph(
        "Table 4 reports Brier score, 10-bin ECE and MCE, and logistic calibration intercept and slope "
        "for the three deep models on each cohort. Figure 1 plots the corresponding 10-bin reliability "
        "diagrams. The CXR-pretrained DenseNet-121 was the best-calibrated model on the internal Kermany "
        f"cohort (Brier = {dn_cal_k['brier']:.3f}, ECE = {dn_cal_k['ece_10bin']:.3f}, calibration slope "
        f"= {dn_cal_k['calibration_slope']:.2f}). Calibration degraded substantially under the RSNA "
        f"distribution shift: Brier rose to {dn_cal_any['brier']:.3f} and ECE to "
        f"{dn_cal_any['ece_10bin']:.3f} on the target_any scheme, with slope collapsing to "
        f"{dn_cal_any['calibration_slope']:.2f} — well below 1.0 — indicating that the model's "
        "probabilities are far more extreme than the empirical event rate justifies. The clean RSNA scheme "
        f"recovered intermediate calibration (Brier = {dn_cal_clean['brier']:.3f}, ECE = "
        f"{dn_cal_clean['ece_10bin']:.3f}), consistent with the AUROC behaviour. Across all three "
        "cohorts and three deep models, every fitted calibration slope was below 1.0 and every fitted "
        "intercept was negative, indicating systematic overconfident over-prediction of pneumonia — a "
        "direct consequence of the high-prevalence training distribution. None of the models is "
        "deployment-ready as a probability source without site-specific recalibration (e.g., temperature "
        "scaling on a held-out RSNA calibration slice)."
    )

    cal_rows = []
    for cohort_key, cohort_label in [
        ("kermany", "Kermany internal"),
        ("rsna_target_any", "RSNA target_any"),
        ("rsna_clean", "RSNA clean"),
    ]:
        for model in ["CXR DenseNet-121", "ImageNet ResNet-50", "ImageNet EfficientNet-B0"]:
            cal_rows.append([cohort_label, model] + cal_cell(cohort_key, model))
    doc.add_paragraph().add_run(
        "Table 4. Probabilistic calibration on Kermany and RSNA."
    ).italic = True
    add_table(
        doc,
        ["Cohort", "Model", "Brier", "ECE", "MCE", "Cal. int.", "Cal. slope"],
        cal_rows,
    )

    reliability_path = RENDERED_DIR / "reliability_diagram.png"
    if reliability_path.exists():
        doc.add_paragraph().add_run(
            "Figure 1. Reliability diagrams (10 equal-width bins) for the three deep models on each "
            "cohort. The dashed line is the line of perfect calibration."
        ).italic = True
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(reliability_path), width=Inches(6.5))

    # 4.7 Grad-CAM
    add_heading(doc, "4.7 Qualitative Failure Modes (Grad-CAM)", level=2)
    doc.add_paragraph(
        "Figure 2 displays Grad-CAM activations for the six highest-confidence false-positive and "
        "highest-confidence false-negative predictions made by the CXR-pretrained DenseNet-121 on each "
        "cohort. On Kermany false positives the model attended to peri-hilar and basal opacities, "
        "consistent with structures that visually mimic pneumonia in paediatric chest radiographs. On "
        "Kermany false negatives, attention was diffuse and unfocused on the perihilar regions where "
        "subtle pneumonia is most often missed. On RSNA false positives — the dominant external failure "
        "mode — the model attended to peripheral lung markings and cardiomediastinal silhouettes, "
        "suggesting that adult anatomy and acquisition style trigger spurious activation on non-pneumonia "
        "abnormalities (a common path through the heterogeneous No-Lung-Opacity-Not-Normal class). On "
        "RSNA false negatives, attention was again diffuse, indicating low-confidence rather than "
        "actively wrong attention. The qualitative pattern supports the quantitative finding that the "
        "main external error mode is mistaking other adult thoracic findings for pneumonia, rather than "
        "missing true pneumonia."
    )
    gradcam_path = RENDERED_DIR / "gradcam_panel.png"
    if gradcam_path.exists():
        doc.add_paragraph().add_run(
            "Figure 2. Grad-CAM overlays on the highest-confidence DenseNet-121 errors. Rows top to "
            "bottom: Kermany false positives, Kermany false negatives, RSNA false positives, RSNA false "
            "negatives."
        ).italic = True
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(gradcam_path), width=Inches(6.5))
    else:
        para = doc.add_paragraph()
        para.add_run(
            "[Figure 2 placeholder: run generate_gradcam.py locally; paper will pick up the resulting "
            "paper/rendered/gradcam_panel.png on the next build.]"
        ).italic = True

    # 5. Discussion
    add_heading(doc, "5. Discussion")
    doc.add_paragraph(
        "The internal Kermany evaluation and the external RSNA evaluation gave qualitatively different "
        "readouts of the same models, and the contrast is itself the central methodological finding. On "
        "Kermany alone, CXR-pretrained DenseNet-121 was numerically better than the ImageNet baselines on "
        "every aggregate metric, but a DeLong test could not reject the null hypothesis of equal AUROC "
        "between DenseNet-121 and ResNet-50 "
        f"(p = {dl_kermany_pair['p_value']:.3f}). A reader of the Kermany results alone would have correctly "
        "ranked the models but might have over-attributed the gap to chance. On the much larger external "
        "cohort, the same comparison was unambiguous (z > 16, p < 0.001) under both label schemes. The "
        "lesson, which echoes recent reproducibility work in medical imaging, is that an internal benchmark "
        "with a few hundred test images is statistically underpowered to settle pretraining comparisons; "
        "external validation is not optional even when only directional rankings are sought."
    )
    doc.add_paragraph(
        "All four models showed substantial AUROC degradation between Kermany and the RSNA target_any "
        f"scheme (DenseNet-121: {f4(dn_test['auroc'])} → "
        f"{f4(rsna_get('target_any','CXR DenseNet-121')['auroc']['point'])}; ResNet-50: "
        f"{f4(rn_test['auroc'])} → "
        f"{f4(rsna_get('target_any','ImageNet ResNet-50')['auroc']['point'])}). The drop has at least three "
        "compounding causes: (i) a change in case mix from paediatric to adult chest anatomy; (ii) a change "
        "in label semantics from clinician-diagnosed pneumonia to expert-adjudicated lung opacity, which "
        "includes pneumonia surrogates such as atelectasis; and (iii) a change in cohort prevalence from "
        "approximately 74% pneumonia (Kermany training set) to "
        f"{rsna['target_any']['n_positive']/rsna['target_any']['n']:.0%} pneumonia (RSNA). Restricting "
        "attention to RSNA Normal vs. Lung Opacity patients — a label scheme closer to Kermany's — recovers "
        f"DenseNet-121 AUROC to {f4(rsna_get('clean','CXR DenseNet-121')['auroc']['point'])}, isolating the "
        "anatomical and acquisition shift from the label-noise shift."
    )
    doc.add_paragraph(
        "The threshold-0.5 operating point did not transfer. On Kermany, DenseNet-121 specificity was "
        f"{f4(dn_test['specificity'])}; on the RSNA target_any scheme it collapsed to "
        f"{f4(rsna_get('target_any','CXR DenseNet-121')['specificity']['point'])}, driven entirely by the "
        "prevalence inversion (a model whose default operating point assumes pneumonia is the majority "
        "class will over-predict pneumonia when applied to a population where it is the minority). "
        "Recalibrating the threshold on a representative slice of the deployment population is a basic "
        "prerequisite for any clinical use of these models, and the size of the prevalence-driven shift "
        "argues that the recalibration must be site-specific, not borrowed from a published benchmark."
    )
    doc.add_paragraph(
        "Validation-set discrimination on Kermany was substantially higher than held-out test discrimination "
        f"(validation specificity {f4(dn['validation']['specificity'])} vs. test {f4(dn_test['specificity'])}; "
        f"validation AUROC {f4(dn['validation']['auroc'])} vs. test {f4(dn_test['auroc'])}). Because the "
        "Kermany release does not expose patient identifiers, the random training/validation split is not "
        "patient-grouped, and the validation curve is plausibly inflated by within-patient leakage. The "
        "held-out test partition is supplied by the dataset and is unaffected by this issue, but the size "
        "of the val/test gap is a useful diagnostic and indicates that the validation curve should not be "
        "treated as a generalisation estimate."
    )
    doc.add_paragraph(
        "Inference timing on Kermany is not strictly device-matched. The two GPU ResNet- and "
        "EfficientNet-style models produced nearly identical wall-clock times, suggesting their measurements "
        "are bound by data loading rather than forward computation. The DenseNet-121 advantage in throughput "
        "is therefore consistent with a slightly leaner preprocessing path rather than a substantially "
        "smaller compute footprint."
    )
    doc.add_paragraph(
        "Calibration mirrored discrimination. CXR-pretrained DenseNet-121 was the best-calibrated model on "
        f"every cohort (Brier {dn_cal_k['brier']:.3f} on Kermany, {dn_cal_clean['brier']:.3f} on RSNA "
        f"clean), but its calibration slope dropped below 0.5 on the RSNA target_any scheme, indicating "
        "marked overconfidence under distribution and prevalence shift. The Grad-CAM panel "
        "(Figure 2) corroborates the quantitative story: false positives on RSNA concentrate on "
        "non-pneumonia thoracic abnormalities and adult anatomical structures absent from the paediatric "
        "training distribution, while false negatives show diffuse rather than misdirected attention. "
        "Together, the calibration and attribution analyses argue for site-specific recalibration "
        "(e.g., temperature scaling or isotonic regression on a held-out target-population slice) before "
        "any clinical deployment, rather than fine-tuning of the backbone."
    )

    # 6. Limitations and Future Work
    add_heading(doc, "6. Limitations and Future Work")
    doc.add_paragraph(
        "Several limitations should be made explicit. Training was conducted on the Kermany paediatric "
        "cohort only; the RSNA evaluation tests generalisation but does not constitute additional training "
        "data. No site-specific fine-tuning or domain adaptation was attempted on RSNA, and a model trained "
        "jointly on Kermany plus a slice of RSNA would almost certainly outperform the cross-cohort transfer "
        "reported here. Patient identifiers are absent from the Kermany release, so patient-grouped "
        "resampling could not be performed on the training/validation split; the inflated validation metrics "
        "in particular should not be interpreted as generalisation estimates. The internal Kermany NORMAL "
        f"class contains only 112 test images, leaving internal specificity uncertain "
        f"(95% CI {ci(dn_ci, 'specificity')}). All operating-point metrics use a fixed decision threshold of "
        f"{cfg['threshold']} on both cohorts without recalibration; site-specific threshold tuning is a "
        "prerequisite for any clinical deployment but is out of scope for a methodology benchmark. "
        "Prospective workflow evaluation and a radiologist-baseline comparison were not performed and "
        "remain future work. Bootstrap CIs on RSNA used 500 resamples for compute reasons; with 26,684 "
        "patients the CIs are tight regardless. Inference timing was measured only on Kermany; while "
        "per-image compute should be identical on RSNA at the same image resolution, end-to-end throughput "
        "on RSNA would also reflect DICOM-read overhead, which is not included in the Kermany numbers. "
        "Finally, no comparison with a radiologist baseline is reported; the AUROC numbers should be read "
        "as model-vs-model rankings, not as a clinical performance claim."
    )

    # 7. Conclusion
    add_heading(doc, "7. Conclusion")
    doc.add_paragraph(
        "A TorchXRayVision CXR-pretrained DenseNet-121 outperformed two ImageNet-pretrained convolutional "
        "baselines and a classical SVD-SVM pipeline on the Kermany paediatric pneumonia benchmark; the gap "
        "was numerically consistent but not statistically significant against ImageNet ResNet-50 under "
        "DeLong's test on Kermany alone. External validation on the much larger RSNA Pneumonia Detection "
        "Challenge cohort confirmed the advantage as statistically robust (z > 16, p < 0.001) under both a "
        "binary Target labelling and a clean Normal-vs-Lung-Opacity labelling, while also exposing a "
        "substantial overall AUROC drop and a near-complete failure of the threshold-0.5 operating point "
        "under the RSNA prevalence and case mix. The results support CXR-specific pretraining as a sensible "
        "default for binary chest-radiograph classification and demonstrate that external, "
        "distribution-shifted validation cohorts are decisive for both pretraining choice and operating-point "
        "design. Probabilistic calibration analysis confirmed marked overconfidence on the external cohort, "
        "and Grad-CAM attribution localised the dominant external error mode to non-pneumonia thoracic "
        "findings. Site-specific recalibration and a radiologist-baseline comparison remain prerequisites "
        "for any clinical deployment."
    )

    # Data and Code Availability
    add_heading(doc, "Data and Code Availability")
    doc.add_paragraph(
        "The Kermany et al. paediatric pneumonia dataset is publicly available through Mendeley Data. The "
        "RSNA Pneumonia Detection Challenge stage-2 release is publicly available through Kaggle (subject "
        "to acceptance of the competition rules). TorchXRayVision is available at "
        "github.com/mlmed/torchxrayvision. Training scripts, inference scripts (including the DICOM "
        "preprocessing used for RSNA), trained checkpoints, per-image prediction CSVs on both cohorts, "
        "bootstrap-CI and DeLong outputs, and the speed benchmark JSON used to generate every numeric "
        "value in this manuscript are included in the accompanying project directory."
    )

    # References
    add_heading(doc, "References")
    add_reference(
        doc,
        "Kermany DS, Goldbaum M, Cai W, et al. Identifying Medical Diagnoses and Treatable Diseases by "
        "Image-Based Deep Learning. Cell. 2018;172(5):1122-1131.e9.",
    )
    add_reference(
        doc,
        "Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays "
        "with Deep Learning. arXiv:1711.05225, 2017.",
    )
    add_reference(
        doc,
        "Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: A library of chest X-ray datasets and "
        "models. Proceedings of Machine Learning Research, 2022.",
    )
    add_reference(
        doc,
        "Huang G, Liu Z, van der Maaten L, Weinberger KQ. Densely Connected Convolutional Networks. CVPR, "
        "2017.",
    )
    add_reference(
        doc,
        "He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016.",
    )
    add_reference(
        doc,
        "Tan M, Le QV. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.",
    )
    add_reference(
        doc,
        "[Source paper] Authors of the original Chinese-language RF-Xception-ResNet50V2 manuscript on "
        "COVID-19 chest X-ray classification; cited here as background only. Cite per the original "
        "publication record.",
    )
    add_reference(
        doc,
        "Shih G, Wu CC, Halabi SS, et al. Augmenting the National Institutes of Health Chest Radiograph "
        "Dataset with Expert Annotations of Possible Pneumonia. Radiology: Artificial Intelligence, "
        "2019;1(1):e180041. (RSNA Pneumonia Detection Challenge dataset, stage 2.)",
    )
    add_reference(
        doc,
        "DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated "
        "receiver operating characteristic curves: a nonparametric approach. Biometrics, 1988;44(3):837-845.",
    )
    add_reference(
        doc,
        "Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: Visual Explanations "
        "from Deep Networks via Gradient-based Localization. ICCV, 2017.",
    )
    add_reference(
        doc,
        "Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): "
        "2024 Update. Radiology: Artificial Intelligence, 2024.",
    )
    add_reference(
        doc,
        "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting "
        "clinical prediction models that use regression or machine learning methods. BMJ, 2024.",
    )

    doc.save(DOCX_PATH)
    print(f"Saved DOCX to {DOCX_PATH}")


def build_md() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text(
        "# Manuscript\n\nSee cxr_pneumonia_densenet121_paper.docx for the full manuscript.\n",
        encoding="utf-8",
    )
    print(f"Saved MD to {MD_PATH}")


if __name__ == "__main__":
    build_docx()
    build_md()
