from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT_DIR = Path("paper")
DOCX_PATH = OUT_DIR / "merged_xray_ai_paper.docx"
MD_PATH = OUT_DIR / "merged_xray_ai_paper.md"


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
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.08

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "Integrated Chest X-Ray Disease Classification Using CNN Feature Fusion, "
        "CXR-Pretrained DenseNet-121, and Classical Machine Learning Baselines"
    )
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(31, 78, 121)

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.add_run("Merged manuscript based on the original PDF paper and the newly trained local models").italic = True

    add_heading(doc, "Abstract")
    doc.add_paragraph(
        "Background: Chest radiography can support the identification of pulmonary infectious disease, including COVID-19 "
        "and pneumonia. The original manuscript proposed a RF-Xception-ResNet50V2 framework for COVID-19 chest X-ray "
        "classification, combining deep CNN feature extraction with a random forest classifier. The present merged study "
        "extends that work by adding a new local experiment for binary pneumonia classification using a CXR-pretrained "
        "DenseNet-121 model and several comparator baselines."
    )
    doc.add_paragraph(
        "Methods: The original COVID-19 experiment used a binary CXR dataset containing 2,300 COVID-19-negative and 2,300 "
        "COVID-19-positive images, with reported comparisons among ResNet50V2, Xception, ResNet50V2-Xception, and "
        "RF-Xception-ResNet50V2. The new pneumonia experiment used a local dataset with 5,216 training images and 502 "
        "held-out test images. The primary new model was a TorchXRayVision CXR-pretrained DenseNet-121 with a binary output "
        "head. Comparators included SVD-SVM, ImageNet-pretrained ResNet-50, and ImageNet-pretrained EfficientNet-B0."
    )
    doc.add_paragraph(
        "Results: In the original COVID-19 experiment, RF-Xception-ResNet50V2 achieved reported precision of 99.2%, recall "
        "of 98.21%, and F1 score of 98.71%. In the new pneumonia experiment, CXR-pretrained DenseNet-121 achieved held-out "
        "test accuracy of 0.9283, sensitivity of 0.9897, specificity of 0.7143, AUROC of 0.9511, and AUPRC of 0.9834. It "
        "outperformed ImageNet ResNet-50, ImageNet EfficientNet-B0, and SVD-SVM on accuracy, specificity, F1, AUROC, and "
        "AUPRC. It was also the fastest measured model, processing 502 test images in 2.097 seconds on GPU."
    )
    doc.add_paragraph(
        "Conclusion: The merged evidence suggests that both CNN feature fusion and CXR-specific pretraining are effective "
        "strategies for chest X-ray disease classification. However, the new DenseNet-121 experiment remains internally "
        "validated only; external validation and patient-level leakage checks are required before clinical claims."
    )

    add_heading(doc, "Keywords")
    doc.add_paragraph(
        "Chest X-ray; COVID-19; pneumonia; DenseNet-121; Xception; ResNet; random forest; SVD-SVM; transfer learning"
    )

    add_heading(doc, "1. Introduction")
    doc.add_paragraph(
        "COVID-19 and pneumonia impose substantial burdens on health systems, and radiographic imaging has been widely used "
        "as part of diagnostic and triage workflows. The original paper emphasized the limitations of RT-PCR testing, "
        "including time cost and false-negative risk, and motivated the use of chest X-ray or CT imaging combined with "
        "machine learning or deep learning for computer-aided diagnosis."
    )
    doc.add_paragraph(
        "The original contribution was an RF-Xception-ResNet50V2 model that fused Xception and ResNet50V2 features and then "
        "applied random forest classification. Building on that direction, the present merged manuscript adds a new "
        "experiment using a CXR-pretrained DenseNet-121 model. This extension is important because domain-specific CXR "
        "pretraining may learn more clinically relevant radiographic features than general natural-image pretraining."
    )

    add_heading(doc, "2. Methods")
    add_heading(doc, "2.1 Original RF-Xception-ResNet50V2 Framework", level=2)
    doc.add_paragraph(
        "The original paper described random forest as an ensemble learning classifier that combines multiple decision trees "
        "to reduce overfitting and improve final prediction. It also described ResNet50V2, which rearranges batch "
        "normalization and activation in residual units, and Xception, which uses depthwise separable convolution to improve "
        "feature extraction efficiency. The proposed RF-Xception-ResNet50V2 method used Xception and ResNet50V2 for image "
        "feature extraction and random forest for final classification."
    )

    add_heading(doc, "2.2 Original COVID-19 Dataset", level=2)
    doc.add_paragraph(
        "The original paper used the public COVIDx CXR-3 dataset from the COVID-Net open-source initiative. The manuscript "
        "reported a binary dataset of 2,300 COVID-19-negative CXR images and 2,300 COVID-19-positive CXR images. For each "
        "class, 1,800 images were used for training, 250 images for testing, and 250 images for final validation."
    )
    add_table(
        doc,
        ["Class", "Training", "Testing", "Validation", "Total"],
        [
            ["COVID-19 negative", "1,800", "250", "250", "2,300"],
            ["COVID-19 positive", "1,800", "250", "250", "2,300"],
            ["Total", "3,600", "500", "500", "4,600"],
        ],
    )

    add_heading(doc, "2.3 New Pneumonia Dataset and Split", level=2)
    doc.add_paragraph(
        "The new local experiment used a chest X-ray dataset organized into NORMAL and PNEUMONIA folders. The original "
        "training set contained 1,341 normal and 3,875 pneumonia images. The held-out test set contained 112 normal and "
        "390 pneumonia images. For deep-learning experiments, 15% of the training set was used as a stratified validation "
        "set, leaving 4,434 training images and 782 validation images."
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

    add_heading(doc, "2.4 New Model Training", level=2)
    doc.add_paragraph(
        "The primary new model was a TorchXRayVision DenseNet-121 initialized with CXR-pretrained weights "
        "(`densenet121-res224-all`). The multi-label classifier was replaced with a single binary output unit. Images were "
        "converted to grayscale, resized to 224 x 224 pixels, and normalized using TorchXRayVision preprocessing. Training "
        "used AdamW, binary cross-entropy with logits, class weighting, batch size 16, 10 epochs, head learning rate 1e-3, "
        "backbone learning rate 1e-5, and weight decay 1e-4. The backbone was frozen for the first two epochs and then "
        "fine-tuned. The best checkpoint was selected by validation AUROC."
    )
    doc.add_paragraph(
        "Comparator models included an SVD-SVM classical baseline, ImageNet-pretrained ResNet-50, and ImageNet-pretrained "
        "EfficientNet-B0. The SVD-SVM used grayscale 64 x 64 images, 120 truncated SVD components, standardized features, "
        "and a class-balanced linear SVM. The retained SVD components explained 0.9016 of the training feature variance."
    )

    add_heading(doc, "2.5 Evaluation", level=2)
    doc.add_paragraph(
        "The original paper reported precision, recall, and F1 score for COVID-19 classification and reported ten-fold "
        "cross-validation accuracy on a small sample. The new experiment reports accuracy, precision, sensitivity/recall, "
        "specificity, F1 score, AUROC, AUPRC, confusion matrices, bootstrap 95% confidence intervals for DenseNet-121, and "
        "inference speed on the held-out test set."
    )

    add_heading(doc, "3. Results")
    add_heading(doc, "3.1 Original COVID-19 Classification Results", level=2)
    add_table(
        doc,
        ["Model", "Precision", "Recall", "F1 score"],
        [
            ["ResNet50V2", "96.2%", "93.58%", "94.87%"],
            ["Xception", "97.0%", "94.36%", "95.66%"],
            ["ResNet50V2-Xception", "98.2%", "96.65%", "97.42%"],
            ["RF-Xception-ResNet50V2", "99.2%", "98.21%", "98.71%"],
        ],
    )
    add_table(
        doc,
        ["Model", "Ten-fold cross-validation accuracy"],
        [
            ["ResNet50V2", "92% +/- 3.53%"],
            ["Xception", "94% +/- 2.87%"],
            ["ResNet50V2-Xception", "96% +/- 2.39%"],
            ["RF-Xception-ResNet50V2", "97% +/- 2.45%"],
        ],
    )

    add_heading(doc, "3.2 New DenseNet-121 Pneumonia Results", level=2)
    primary = densenet["test"]
    add_table(
        doc,
        ["Metric", "Point estimate", "Bootstrap 95% CI"],
        [
            ["Accuracy", fmt(primary["accuracy"]), ci_text(densenet_ci, "accuracy")],
            ["Precision", fmt(primary["precision"]), ci_text(densenet_ci, "precision")],
            ["Sensitivity/recall", fmt(primary["recall_sensitivity"]), ci_text(densenet_ci, "sensitivity_recall")],
            ["Specificity", fmt(primary["specificity"]), ci_text(densenet_ci, "specificity")],
            ["F1 score", fmt(primary["f1"]), ci_text(densenet_ci, "f1")],
            ["AUROC", fmt(primary["auroc"]), ci_text(densenet_ci, "auroc")],
            ["AUPRC", fmt(primary["auprc"]), ci_text(densenet_ci, "auprc")],
        ],
    )
    doc.add_paragraph(
        "The DenseNet-121 confusion matrix was [[80, 32], [4, 386]], indicating 80 true-negative normal images, 32 "
        "false-positive pneumonia predictions, 4 false-negative pneumonia cases, and 386 true-positive pneumonia cases."
    )

    add_heading(doc, "3.3 New Model Comparison", level=2)
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUROC", "AUPRC"],
        [
            [
                "CXR-pretrained DenseNet-121",
                fmt(primary["accuracy"]),
                fmt(primary["precision"]),
                fmt(primary["recall_sensitivity"]),
                fmt(primary["specificity"]),
                fmt(primary["f1"]),
                fmt(primary["auroc"]),
                fmt(primary["auprc"]),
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
            ],
        ],
    )

    add_heading(doc, "3.4 Inference Speed", level=2)
    speed_table = []
    for row in sorted(speed_rows, key=lambda item: item["seconds"]):
        speed_table.append(
            [
                row["model"],
                "GPU" if row["device"] == "cuda" else "CPU",
                f"{row['seconds']:.3f}",
                f"{row['images_per_second']:.2f}",
                f"{row['milliseconds_per_image']:.2f}",
            ]
        )
    add_table(doc, ["Model", "Device", "Seconds", "Images/sec", "ms/image"], speed_table)

    add_heading(doc, "4. Discussion")
    doc.add_paragraph(
        "The original paper demonstrated that combining Xception and ResNet50V2 features with random forest classification "
        "improved reported COVID-19 classification results compared with individual CNN baselines. The new experiment shows "
        "that CXR-specific pretraining also provides a strong strategy for chest X-ray disease classification. Compared with "
        "ImageNet-pretrained ResNet-50, ImageNet-pretrained EfficientNet-B0, and SVD-SVM, the CXR-pretrained DenseNet-121 "
        "achieved the strongest overall balance of discrimination, F1 score, specificity, and speed."
    )
    doc.add_paragraph(
        "However, the two experiments should not be interpreted as a direct disease-to-disease comparison. The original "
        "experiment addressed COVID-19 classification, whereas the new experiment addressed normal versus pneumonia "
        "classification using a different dataset. The merged manuscript therefore supports a broader methodological "
        "conclusion: chest X-ray classification benefits from feature-fusion CNN approaches and from domain-pretrained CXR "
        "models, but each disease task requires independent validation."
    )

    add_heading(doc, "5. Limitations")
    for item in [
        "The original COVID-19 results were extracted from the PDF and were not rerun locally.",
        "The new pneumonia model was internally validated only; no external validation cohort was evaluated.",
        "Patient-level identifiers were not available in the local image folders, so patient-level leakage could not be formally excluded.",
        "The pneumonia test set contained only 112 normal images, so the specificity estimate remains uncertain.",
        "Grad-CAM, calibration analysis, threshold optimization, and prospective workflow evaluation remain future work.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    add_heading(doc, "6. Conclusion")
    doc.add_paragraph(
        "The merged study combines the original RF-Xception-ResNet50V2 COVID-19 classification framework with a new "
        "CXR-pretrained DenseNet-121 pneumonia classification experiment. The original feature-fusion model achieved strong "
        "reported COVID-19 results, while the new DenseNet-121 model achieved the best internal performance and fastest "
        "inference among the newly trained baselines. These results support continued development of CXR-specific deep "
        "learning models, but external validation is essential before clinical use."
    )

    add_heading(doc, "References")
    refs = [
        "Ai T, Yang Z, Hou H, et al. Correlation of Chest CT and RT-PCR Testing for Coronavirus Disease 2019 (COVID-19) in China. Radiology, 2020;296(2):E32-E40.",
        "Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225, 2017.",
        "Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: A library of chest X-ray datasets and models. Proceedings of Machine Learning Research, 2022.",
        "Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 2024.",
        "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 2024.",
    ]
    for ref in refs:
        add_reference(doc, ref)

    doc.save(DOCX_PATH)


def build_markdown() -> None:
    densenet = load_json("models_cxr_densenet121/metrics.json")
    speed_rows = load_json("model_comparison/model_speed.json")
    comparison = Path("model_comparison/model_comparison.md").read_text(encoding="utf-8")
    primary = densenet["test"]
    speed_md = "\n".join(
        [
            "| Model | Device | Seconds | Images/sec | ms/image |",
            "| --- | --- | ---: | ---: | ---: |",
            *[
                f"| {row['model']} | {'GPU' if row['device'] == 'cuda' else 'CPU'} | {row['seconds']:.3f} | {row['images_per_second']:.2f} | {row['milliseconds_per_image']:.2f} |"
                for row in sorted(speed_rows, key=lambda item: item["seconds"])
            ],
        ]
    )
    md = f"""# Integrated Chest X-Ray Disease Classification

This merged manuscript combines the original PDF paper's RF-Xception-ResNet50V2 COVID-19 X-ray classification content with the newly trained pneumonia classification models.

## Original COVID-19 Results from the PDF

| Model | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: |
| ResNet50V2 | 96.2% | 93.58% | 94.87% |
| Xception | 97.0% | 94.36% | 95.66% |
| ResNet50V2-Xception | 98.2% | 96.65% | 97.42% |
| RF-Xception-ResNet50V2 | 99.2% | 98.21% | 98.71% |

## New Pneumonia DenseNet-121 Result

DenseNet-121 achieved accuracy {fmt(primary['accuracy'])}, sensitivity {fmt(primary['recall_sensitivity'])}, specificity {fmt(primary['specificity'])}, AUROC {fmt(primary['auroc'])}, and AUPRC {fmt(primary['auprc'])}.

{comparison}

## Inference Speed

{speed_md}

## Key Limitation

The original COVID-19 experiment and the new pneumonia experiment use different datasets and disease labels, so they should be presented as complementary experiments rather than a direct disease-to-disease comparison.
"""
    MD_PATH.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    build_docx()
    build_markdown()
    print(DOCX_PATH)
    print(MD_PATH)
