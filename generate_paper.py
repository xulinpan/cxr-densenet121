from __future__ import annotations

import json
from pathlib import Path

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ModuleNotFoundError as exc:
    raise SystemExit(
        "The manuscript generator requires the package named 'python-docx'.\n"
        "Your Python is probably importing the old package named 'docx' instead.\n\n"
        "Fix it with:\n"
        "  python -m pip uninstall -y docx\n"
        "  python -m pip install python-docx\n\n"
        "Then rerun:\n"
        "  python generate_paper.py"
    ) from exc


OUT_DIR = Path("paper")
DOCX_PATH = OUT_DIR / "cxr_pneumonia_ai_manuscript.docx"
MD_PATH = OUT_DIR / "cxr_pneumonia_ai_manuscript.md"


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.4f}"


def ci_text(ci: dict, key: str) -> str:
    item = ci[key]
    return f"{item['ci95_low']:.4f}-{item['ci95_high']:.4f}"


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


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    header_cells = table.rows[0].cells
    for cell, header in zip(header_cells, headers):
        set_cell_text(cell, header, bold=True)
        set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            set_cell_text(cell, text)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    document.add_paragraph()


def add_heading(document: Document, text: str, level: int = 1) -> None:
    paragraph = document.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.color.rgb = RGBColor(31, 78, 121)


def add_reference(document: Document, number: int, text: str) -> None:
    p = document.add_paragraph(style="List Number")
    p.add_run(text)


def build_docx() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    densenet = load_json("models_cxr_densenet121/metrics.json")
    densenet_ci = load_json("models_cxr_densenet121/analysis/journal_metrics.json")["bootstrap_95ci"]
    resnet = load_json("models_resnet50_imagenet/metrics.json")
    efficientnet = load_json("models_efficientnet_b0_imagenet/metrics.json")
    svd = load_json("models/svd_svm_metrics.json")
    speed_rows = load_json("model_comparison/model_speed.json")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)
    styles["Normal"].paragraph_format.line_spacing = 1.08
    styles["Normal"].paragraph_format.space_after = Pt(6)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run(
        "Chest X-Ray Pneumonia Classification Using a CXR-Pretrained DenseNet-121 Model: "
        "An Internal Validation Study with Classical and CNN Baselines"
    )
    r.bold = True
    r.font.name = "Arial"
    r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(31, 78, 121)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Draft manuscript generated from local model-training results").italic = True

    add_heading(doc, "Abstract")
    doc.add_paragraph(
        "Background: Chest radiography is widely used for pneumonia assessment, and deep learning methods may support "
        "image-based triage when evaluated rigorously. This study developed and internally validated a chest-X-ray-"
        "pretrained DenseNet-121 model for binary classification of normal versus pneumonia chest radiographs and compared "
        "its performance with classical and ImageNet-pretrained baselines."
    )
    doc.add_paragraph(
        "Methods: A local chest X-ray dataset organized into NORMAL and PNEUMONIA classes was used. The original training "
        "set contained 5,216 images and the held-out test set contained 502 images. Fifteen percent of the training set was "
        "stratified into an internal validation set, yielding 4,434 training images, 782 validation images, and 502 test "
        "images. The primary model was a TorchXRayVision CXR-pretrained DenseNet-121 model with a binary output head. "
        "Comparator models included an SVD-SVM baseline, ImageNet-pretrained ResNet-50, and ImageNet-pretrained "
        "EfficientNet-B0. Performance was assessed using accuracy, precision, sensitivity, specificity, F1 score, AUROC, "
        "and AUPRC. Bootstrap 95% confidence intervals were calculated for the primary model."
    )
    doc.add_paragraph(
        "Results: The CXR-pretrained DenseNet-121 achieved test accuracy of 0.9283, sensitivity of 0.9897, specificity of "
        "0.7143, F1 score of 0.9554, AUROC of 0.9511, and AUPRC of 0.9834. It outperformed ResNet-50, EfficientNet-B0, "
        "and SVD-SVM on AUROC, AUPRC, F1 score, accuracy, and specificity. The confusion matrix for DenseNet-121 was "
        "[[80, 32], [4, 386]], corresponding to 4 false-negative pneumonia cases and 32 false-positive pneumonia predictions. "
        "DenseNet-121 also had the fastest measured inference among the trained models, processing 502 test images in "
        "2.097 seconds on GPU."
    )
    doc.add_paragraph(
        "Conclusion: A CXR-pretrained DenseNet-121 model outperformed classical and ImageNet-pretrained comparator models "
        "for internal pneumonia classification. However, moderate specificity and the absence of external validation limit "
        "clinical generalizability. The model should be considered a promising internally validated research model rather "
        "than a clinical diagnostic system."
    )

    add_heading(doc, "Keywords")
    doc.add_paragraph("Chest X-ray; pneumonia; DenseNet-121; transfer learning; medical artificial intelligence; TorchXRayVision")

    add_heading(doc, "Introduction")
    doc.add_paragraph(
        "Pneumonia remains an important cause of morbidity and mortality worldwide, and chest radiography is frequently "
        "used in diagnostic pathways. Automated image-classification models have been investigated as tools for decision "
        "support and triage, particularly when radiology resources are constrained. Deep convolutional neural networks have "
        "shown strong performance in chest radiograph interpretation, with DenseNet-121 architectures receiving particular "
        "attention after CheXNet demonstrated pneumonia detection using a 121-layer DenseNet model [1]."
    )
    doc.add_paragraph(
        "For medical imaging tasks, domain-specific pretraining may provide more relevant visual representations than "
        "general natural-image pretraining. TorchXRayVision provides chest-X-ray datasets, pretrained models, and "
        "standardized utilities for CXR research [2]. In this study, we used a TorchXRayVision CXR-pretrained DenseNet-121 "
        "as the primary model and compared it against ImageNet-pretrained CNN baselines and a classical SVD-SVM approach."
    )
    doc.add_paragraph(
        "The objective was to determine whether CXR-specific pretraining improved internal classification performance for "
        "normal versus pneumonia chest radiographs. The study was designed as a retrospective internal validation "
        "experiment and is reported with attention to transparency principles emphasized in CLAIM 2024 and TRIPOD+AI [3,4]."
    )

    add_heading(doc, "Materials and Methods")
    add_heading(doc, "Dataset", level=2)
    doc.add_paragraph(
        "The dataset was stored locally with separate train and test folders and two class labels: NORMAL and PNEUMONIA. "
        "The original training partition included 1,341 normal and 3,875 pneumonia images. The held-out test partition "
        "included 112 normal and 390 pneumonia images. For deep learning experiments, a stratified 15% validation split was "
        "created from the original training partition, resulting in 4,434 training images and 782 validation images. The "
        "test set was not used for model selection."
    )
    add_table(
        doc,
        ["Split", "Normal", "Pneumonia", "Total"],
        [
            ["Training", "1,140", "3,294", "4,434"],
            ["Validation", "201", "581", "782"],
            ["Held-out test", "112", "390", "502"],
        ],
    )

    add_heading(doc, "Primary Model", level=2)
    doc.add_paragraph(
        "The primary model was a DenseNet-121 architecture initialized with TorchXRayVision CXR-pretrained weights "
        "(`densenet121-res224-all`). The original multi-label classifier was replaced with a single binary output unit. "
        "Images were converted to single-channel grayscale, resized to 224 x 224 pixels, and normalized using the "
        "TorchXRayVision chest X-ray normalization procedure. The model was trained for 10 epochs using AdamW optimization, "
        "binary cross-entropy with logits, class weighting based on the training class distribution, batch size 16, head "
        "learning rate 1e-3, backbone learning rate 1e-5, and weight decay 1e-4. The backbone was frozen for the first two "
        "epochs and then fine-tuned. The best checkpoint was selected by validation AUROC."
    )

    add_heading(doc, "Comparator Models", level=2)
    doc.add_paragraph(
        "Three comparator models were trained. First, a classical SVD-SVM baseline converted images to grayscale, resized "
        "them to 64 x 64 pixels, flattened pixel intensities into 4,096-dimensional vectors, standardized features, reduced "
        "dimensionality to 120 components with truncated SVD, and trained a class-balanced linear SVM. The retained SVD "
        "components explained 0.9016 of the training feature variance. Second, an ImageNet-pretrained ResNet-50 was fine-"
        "tuned using the same split strategy as the primary model. Third, an ImageNet-pretrained EfficientNet-B0 was trained "
        "with the same approach. ImageNet-pretrained models used RGB inputs resized to 224 x 224 pixels with standard "
        "ImageNet normalization."
    )

    add_heading(doc, "Evaluation", level=2)
    doc.add_paragraph(
        "Model performance was evaluated on the held-out test set using accuracy, precision, sensitivity/recall, "
        "specificity, F1 score, AUROC, AUPRC, and confusion matrices. For the primary DenseNet-121 model, bootstrap 95% "
        "confidence intervals were estimated with 1,000 resamples. Unless otherwise stated, classification metrics used a "
        "probability threshold of 0.5. Confusion matrices are reported as [[TN, FP], [FN, TP]]."
    )

    add_heading(doc, "Results")
    add_heading(doc, "Primary Model Performance", level=2)
    primary = densenet["test"]
    rows = [
        ["Accuracy", fmt(primary["accuracy"]), ci_text(densenet_ci, "accuracy")],
        ["Precision", fmt(primary["precision"]), ci_text(densenet_ci, "precision")],
        ["Sensitivity/recall", fmt(primary["recall_sensitivity"]), ci_text(densenet_ci, "sensitivity_recall")],
        ["Specificity", fmt(primary["specificity"]), ci_text(densenet_ci, "specificity")],
        ["F1 score", fmt(primary["f1"]), ci_text(densenet_ci, "f1")],
        ["AUROC", fmt(primary["auroc"]), ci_text(densenet_ci, "auroc")],
        ["AUPRC", fmt(primary["auprc"]), ci_text(densenet_ci, "auprc")],
    ]
    add_table(doc, ["Metric", "Point estimate", "Bootstrap 95% CI"], rows)
    doc.add_paragraph(
        "The CXR-pretrained DenseNet-121 achieved high sensitivity for pneumonia detection, with only 4 false-negative "
        "pneumonia cases among 390 pneumonia test images. Specificity was lower than sensitivity, with 32 of 112 normal "
        "test images classified as pneumonia."
    )

    add_heading(doc, "Model Comparison", level=2)
    model_rows = [
        [
            "CXR-pretrained DenseNet-121",
            fmt(primary["accuracy"]),
            fmt(primary["precision"]),
            fmt(primary["recall_sensitivity"]),
            fmt(primary["specificity"]),
            fmt(primary["f1"]),
            fmt(primary["auroc"]),
            fmt(primary["auprc"]),
            str(primary["confusion_matrix"]),
        ],
        [
            "ImageNet ResNet-50",
            fmt(resnet["test"]["accuracy"]),
            fmt(resnet["test"]["precision"]),
            fmt(resnet["test"]["recall_sensitivity"]),
            fmt(resnet["test"]["specificity"]),
            fmt(resnet["test"]["f1"]),
            fmt(resnet["test"]["auroc"]),
            fmt(resnet["test"]["auprc"]),
            str(resnet["test"]["confusion_matrix"]),
        ],
        [
            "ImageNet EfficientNet-B0",
            fmt(efficientnet["test"]["accuracy"]),
            fmt(efficientnet["test"]["precision"]),
            fmt(efficientnet["test"]["recall_sensitivity"]),
            fmt(efficientnet["test"]["specificity"]),
            fmt(efficientnet["test"]["f1"]),
            fmt(efficientnet["test"]["auroc"]),
            fmt(efficientnet["test"]["auprc"]),
            str(efficientnet["test"]["confusion_matrix"]),
        ],
        [
            "SVD-SVM",
            fmt(svd["accuracy"]),
            fmt(svd["precision"]),
            fmt(svd["recall"]),
            fmt(svd["confusion_matrix"][0][0] / sum(svd["confusion_matrix"][0])),
            fmt(svd["f1"]),
            fmt(svd["roc_auc"]),
            "N/A",
            str(svd["confusion_matrix"]),
        ],
    ]
    add_table(
        doc,
        ["Model", "Acc.", "Precision", "Sensitivity", "Specificity", "F1", "AUROC", "AUPRC", "Confusion matrix"],
        model_rows,
    )
    doc.add_paragraph(
        "The CXR-pretrained DenseNet-121 outperformed all comparator models on accuracy, specificity, F1 score, AUROC, and "
        "AUPRC. EfficientNet-B0 achieved the highest sensitivity, but at the cost of substantially lower specificity. The "
        "classical SVD-SVM baseline performed worst overall, particularly for specificity."
    )

    add_heading(doc, "Inference Speed", level=2)
    speed_table_rows = [
        [
            row["model"],
            "GPU" if row["device"] == "cuda" else "CPU",
            f"{row['seconds']:.3f}",
            f"{row['images_per_second']:.2f}",
            f"{row['milliseconds_per_image']:.2f}",
        ]
        for row in speed_rows
    ]
    speed_table_rows.sort(key=lambda row: float(row[2]))
    add_table(doc, ["Model", "Device", "Seconds", "Images/sec", "ms/image"], speed_table_rows)
    doc.add_paragraph(
        "Inference timing was measured on the 502-image held-out test set. The CXR-pretrained DenseNet-121 was the fastest "
        "model in this benchmark, requiring 2.097 seconds for the full test set, equivalent to 239.36 images per second "
        "and 4.18 ms per image. Although the SVD-SVM model is architecturally simpler, its CPU-based image preprocessing "
        "and scikit-learn inference path was slower in this end-to-end measurement."
    )

    add_heading(doc, "Discussion")
    doc.add_paragraph(
        "The results support the value of CXR-specific pretraining for pneumonia classification. Although ImageNet-pretrained "
        "ResNet-50 and EfficientNet-B0 achieved high sensitivity, the CXR-pretrained DenseNet-121 provided a better balance "
        "between sensitivity and specificity and achieved the highest AUROC and AUPRC. These findings are consistent with "
        "the rationale that representations learned from chest radiographs are better aligned with radiographic disease "
        "patterns than representations learned from natural images. In addition, the DenseNet-121 model was fastest in the "
        "measured GPU inference benchmark, suggesting that domain-specific pretraining did not require a runtime-efficiency "
        "tradeoff in this experiment."
    )
    doc.add_paragraph(
        "The SVD-SVM baseline remained useful as a transparent classical comparator. However, reducing raw pixel vectors to "
        "SVD components does not explicitly model spatially localized disease patterns, likely limiting performance. By "
        "contrast, convolutional architectures can learn hierarchical visual features and may better capture opacities and "
        "texture changes associated with pneumonia."
    )
    doc.add_paragraph(
        "Despite strong internal results, the model is not ready for clinical deployment. The specificity of 0.7143 indicates "
        "a meaningful false-positive burden among normal images. In a clinical triage setting, high sensitivity may be "
        "desirable, but specificity must be considered to avoid unnecessary follow-up imaging, treatment, or clinician "
        "workload. Threshold tuning may improve the sensitivity-specificity tradeoff, but any threshold should be selected "
        "on validation data and confirmed on an external test cohort."
    )

    add_heading(doc, "Limitations")
    for text in [
        "This was an internal validation study using one local dataset; no external validation cohort was evaluated.",
        "Patient-level identifiers were not available in the current file structure, so patient-level leakage could not be formally excluded.",
        "The dataset was class-imbalanced, with many more pneumonia than normal images.",
        "The test set contained only 112 normal images, leading to uncertainty in the specificity estimate.",
        "No radiologist adjudication, calibration analysis, decision-curve analysis, or prospective workflow assessment was performed.",
        "Grad-CAM or other explainability analyses were not yet included, so the model's image-region reliance remains unverified.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    add_heading(doc, "Conclusion")
    doc.add_paragraph(
        "A CXR-pretrained DenseNet-121 model achieved strong internal performance for binary classification of normal versus "
        "pneumonia chest radiographs and outperformed ImageNet-pretrained CNN baselines and a classical SVD-SVM baseline. "
        "The findings support continued development of domain-pretrained chest radiograph models. External validation, "
        "patient-level split verification, explainability analysis, and threshold optimization are required before making "
        "clinical claims."
    )

    add_heading(doc, "Data and Code Availability")
    doc.add_paragraph(
        "The models and analysis outputs were generated locally in the project workspace. Key artifacts include the trained "
        "DenseNet checkpoint, model-comparison table, ROC and precision-recall curves, and bootstrap confidence-interval "
        "analysis files."
    )

    add_heading(doc, "Ethical and Clinical Use Statement")
    doc.add_paragraph(
        "This model is intended for retrospective research and educational use only. It is not a cleared or validated medical "
        "device and should not be used for diagnosis, treatment decisions, or clinical triage without appropriate external "
        "validation, regulatory review, and prospective clinical evaluation."
    )

    add_heading(doc, "References")
    refs = [
        "Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225, 2017. https://arxiv.org/abs/1711.05225",
        "Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: A library of chest X-ray datasets and models. Proceedings of Machine Learning Research, 2022. https://proceedings.mlr.press/v172/cohen22a.html",
        "Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 2024;6(4):e240300. https://doi.org/10.1148/ryai.240300",
        "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378",
    ]
    for i, ref in enumerate(refs, start=1):
        add_reference(doc, i, ref)

    doc.save(DOCX_PATH)


def build_markdown() -> None:
    densenet = load_json("models_cxr_densenet121/metrics.json")
    ci = load_json("models_cxr_densenet121/analysis/journal_metrics.json")["bootstrap_95ci"]
    comparison = Path("model_comparison/model_comparison.md").read_text(encoding="utf-8")
    speed = load_json("model_comparison/model_speed.json")
    primary = densenet["test"]
    speed_lines = [
        "| Model | Device | Seconds | Images/sec | ms/image |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in sorted(speed, key=lambda item: item["seconds"]):
        device = "GPU" if row["device"] == "cuda" else "CPU"
        speed_lines.append(
            f"| {row['model']} | {device} | {row['seconds']:.3f} | "
            f"{row['images_per_second']:.2f} | {row['milliseconds_per_image']:.2f} |"
        )
    speed_table_md = "\n".join(speed_lines)
    md = f"""# Chest X-Ray Pneumonia Classification Using a CXR-Pretrained DenseNet-121 Model

## Abstract

**Background:** This study developed and internally validated a chest-X-ray-pretrained DenseNet-121 model for binary classification of normal versus pneumonia chest radiographs.

**Methods:** The original training set contained 5,216 images and the held-out test set contained 502 images. Fifteen percent of the training set was stratified into an internal validation set, yielding 4,434 training images, 782 validation images, and 502 test images. The primary model used TorchXRayVision CXR-pretrained DenseNet-121 weights. Comparators included SVD-SVM, ImageNet ResNet-50, and ImageNet EfficientNet-B0.

**Results:** DenseNet-121 achieved accuracy {fmt(primary['accuracy'])}, sensitivity {fmt(primary['recall_sensitivity'])}, specificity {fmt(primary['specificity'])}, F1 {fmt(primary['f1'])}, AUROC {fmt(primary['auroc'])}, and AUPRC {fmt(primary['auprc'])}. The confusion matrix was {primary['confusion_matrix']}.

**Conclusion:** The CXR-pretrained DenseNet-121 outperformed all comparator models internally, but external validation is required before clinical claims.

## Primary Model 95% Confidence Intervals

| Metric | Point estimate | 95% CI |
| --- | ---: | ---: |
| Accuracy | {fmt(primary['accuracy'])} | {ci_text(ci, 'accuracy')} |
| Precision | {fmt(primary['precision'])} | {ci_text(ci, 'precision')} |
| Sensitivity | {fmt(primary['recall_sensitivity'])} | {ci_text(ci, 'sensitivity_recall')} |
| Specificity | {fmt(primary['specificity'])} | {ci_text(ci, 'specificity')} |
| F1 | {fmt(primary['f1'])} | {ci_text(ci, 'f1')} |
| AUROC | {fmt(primary['auroc'])} | {ci_text(ci, 'auroc')} |
| AUPRC | {fmt(primary['auprc'])} | {ci_text(ci, 'auprc')} |

{comparison}

## Inference Speed

Inference speed was measured on the 502-image held-out test set.

{speed_table_md}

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
"""
    MD_PATH.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    build_docx()
    build_markdown()
    print(DOCX_PATH)
    print(MD_PATH)
