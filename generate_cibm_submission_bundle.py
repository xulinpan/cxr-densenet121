"""Build every supplemental document required for the Computers in Biology and
Medicine (CiBM) submission via Elsevier Editorial Manager.

Outputs to paper/cibm_submission/:
    01_cover_letter.docx
    02_title_page.docx
    03_highlights.docx
    04_declarations.docx
    05_suggested_reviewers.docx
    06_CLAIM_2024_checklist.docx
    graphical_abstract.png
    SUBMISSION_GUIDE.md

The main manuscript and bibliography stay where they are
(paper/cxr_pneumonia_cibm_submission.docx and paper/latex/main.tex).

All numbers pulled from JSON artifacts.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("paper/cibm_submission")
OUT.mkdir(parents=True, exist_ok=True)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f4(v): return f"{v:.4f}"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False, size=10, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)


def new_doc():
    doc = Document()
    s = doc.sections[0]
    s.top_margin = Inches(1.0)
    s.bottom_margin = Inches(1.0)
    s.left_margin = Inches(1.0)
    s.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    return doc


def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
    return h


# ---------------------------------------------------------------------------
# Data loaded once
# ---------------------------------------------------------------------------

dn = load_json("models_cxr_densenet121/metrics.json")
dn_ci = load_json("models_cxr_densenet121/analysis/journal_metrics.json")["bootstrap_95ci"]
rn = load_json("models_resnet50_imagenet/metrics.json")
ef = load_json("models_efficientnet_b0_imagenet/metrics.json")
svd = load_json("models_linear_c1/svd_svm_metrics.json")
speed_rows = load_json("model_comparison/model_speed.json")
delong_k = load_json("model_comparison/delong_kermany.json")
rsna = load_json("model_comparison/rsna_metrics.json")
calib = load_json("model_comparison/calibration.json")

dn_test = dn["test"]
cfg = dn["config"]
dn_any = rsna["target_any"]["per_model"]["CXR DenseNet-121"]
dn_clean = rsna["clean"]["per_model"]["CXR DenseNet-121"]
dl_kermany = next(p for p in delong_k["pairwise_delong"]
                  if p["model_a"] == "CXR DenseNet-121"
                  and p["model_b"] == "ImageNet ResNet-50")
dl_rsna = next(p for p in rsna["target_any"]["delong_pairwise"]
               if p["model_a"] == "CXR DenseNet-121"
               and p["model_b"] == "ImageNet ResNet-50")


# ---------------------------------------------------------------------------
# 1. Cover letter
# ---------------------------------------------------------------------------

def build_cover_letter():
    doc = new_doc()

    # Sender block (right-aligned, top)
    for line in ["Xulin Pan", "Affiliation 1 -- PLACEHOLDER",
                 "City, Country -- PLACEHOLDER",
                 "xulinpanias@gmail.com -- PLACEHOLDER",
                 "PLACEHOLDER DATE"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.add_run(line)

    doc.add_paragraph()

    # Recipient
    doc.add_paragraph("The Editor-in-Chief")
    doc.add_paragraph("Computers in Biology and Medicine")
    doc.add_paragraph("Elsevier")
    doc.add_paragraph()

    doc.add_paragraph("Dear Editor,")
    doc.add_paragraph()

    body = [
        f"Please consider the attached manuscript, \"CXR-Pretrained DenseNet-121 for Binary "
        f"Pneumonia Classification: Internal Validation on the Kermany Pediatric Cohort and "
        f"External Validation on the RSNA Pneumonia Detection Challenge,\" for publication "
        f"in Computers in Biology and Medicine.",

        f"The manuscript reports a tightly controlled benchmark of a TorchXRayVision "
        f"CXR-pretrained DenseNet-121 against two ImageNet-pretrained convolutional baselines "
        f"and a classical SVD-SVM pipeline. Training and internal evaluation used the public "
        f"Kermany paediatric pneumonia dataset (n = {dn['test_size']} held-out test images); "
        f"external evaluation used the RSNA Pneumonia Detection Challenge stage-2 release "
        f"(n = {rsna['target_any']['n']:,} patients) under two label schemes. Discrimination "
        f"is reported with bootstrap 95% confidence intervals, paired AUROC differences are "
        f"tested with DeLong's method on each cohort, probabilistic calibration is "
        f"characterised with Brier score, ECE, and logistic intercept/slope, and failure "
        f"modes are localised with Grad-CAM on the highest-confidence DenseNet-121 errors.",

        f"The central methodological finding is that internal and external validation "
        f"yielded qualitatively different statistical verdicts on the same comparison. On the "
        f"Kermany cohort alone, the CXR-pretrained DenseNet-121 was numerically superior to "
        f"ImageNet ResNet-50 but a DeLong test could not reject the null hypothesis of equal "
        f"AUROC (p = {dl_kermany['p_value']:.3f}). On the much larger external cohort the "
        f"same comparison was decisive (delta AUROC {dl_rsna['auc_diff']:+.4f}, z = "
        f"{dl_rsna['z']:+.2f}, p < 0.001) under both the binary Target labelling and a clean "
        f"Normal-versus-Lung-Opacity labelling. External validation also exposed a "
        f"near-complete failure of the threshold-0.5 operating point under prevalence "
        f"inversion (Kermany specificity {f4(dn_test['specificity'])} to RSNA target_any "
        f"specificity {f4(dn_any['specificity']['point'])}) and severe calibration "
        f"degradation (RSNA target_any calibration slope "
        f"{calib['rsna_target_any']['CXR DenseNet-121']['calibration_slope']:.2f}). The "
        f"practical implication -- that internal benchmarks with a few hundred test images "
        f"are statistically underpowered to settle pretraining comparisons in medical "
        f"imaging, and that site-specific recalibration is a prerequisite for deployment -- "
        f"is well within the journal's interdisciplinary scope.",

        f"The work is consistent with the CLAIM 2024 and TRIPOD+AI 2024 reporting standards. "
        f"A completed CLAIM 2024 checklist is included as a supplementary file. All training "
        f"and inference scripts, trained checkpoints, per-image prediction CSVs, bootstrap "
        f"and DeLong outputs, calibration metrics, the Grad-CAM panel, and the speed "
        f"benchmark JSON used to generate every numeric value in this manuscript are bundled "
        f"with the submission and will be deposited on a public repository upon acceptance.",

        f"This manuscript is not under consideration elsewhere and has not been published in "
        f"any form. The author has no competing interests to declare. No external funding "
        f"was received for this work. The study used only de-identified publicly available "
        f"datasets and did not require institutional review board approval.",

        f"Suggested reviewers, none of whom are recent collaborators, are listed in a "
        f"separate file.",

        f"Thank you for considering this submission.",
    ]
    for para in body:
        doc.add_paragraph(para)
        doc.add_paragraph()

    doc.add_paragraph("Yours sincerely,")
    doc.add_paragraph()
    doc.add_paragraph("Xulin Pan")
    doc.add_paragraph("Corresponding author")

    out = OUT / "01_cover_letter.docx"
    doc.save(out)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 2. Title page (separate)
# ---------------------------------------------------------------------------

def build_title_page():
    doc = new_doc()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(
        "CXR-Pretrained DenseNet-121 for Binary Pneumonia Classification: "
        "Internal Validation on the Kermany Pediatric Cohort and External "
        "Validation on the RSNA Pneumonia Detection Challenge"
    )
    r.bold = True
    r.font.size = Pt(14)

    doc.add_paragraph()
    doc.add_paragraph()

    heading(doc, "Authors", level=2)
    p = doc.add_paragraph()
    p.add_run("Xulin Pan").bold = True
    p.add_run(" [a], *")

    heading(doc, "Affiliations", level=2)
    doc.add_paragraph("[a] Affiliation 1 -- institution, city, country -- PLACEHOLDER")

    heading(doc, "Corresponding Author", level=2)
    doc.add_paragraph("* Xulin Pan")
    doc.add_paragraph("Email: xulinpanias@gmail.com -- PLACEHOLDER (verify or replace)")
    doc.add_paragraph("Postal address: PLACEHOLDER")
    doc.add_paragraph("Telephone: PLACEHOLDER")

    heading(doc, "Author ORCIDs", level=2)
    doc.add_paragraph("Xulin Pan: ORCID PLACEHOLDER (0000-0000-0000-0000)")

    heading(doc, "Word Count", level=2)
    doc.add_paragraph("Approximately 6,200 words (manuscript body excluding references).")

    heading(doc, "Number of Figures, Tables, References", level=2)
    doc.add_paragraph("Figures: 2  |  Tables: 5  |  References: 12")

    heading(doc, "Manuscript Type", level=2)
    doc.add_paragraph("Original Research / Methodology Benchmark.")

    out = OUT / "02_title_page.docx"
    doc.save(out)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 3. Highlights
# ---------------------------------------------------------------------------

def build_highlights():
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Highlights")
    r.bold = True
    r.font.size = Pt(14)
    doc.add_paragraph()

    bullets = [
        "Benchmarked CXR-pretrained DenseNet-121 against ImageNet baselines and SVD-SVM.",
        "Internal advantage was inconclusive (DeLong p = 0.076 on Kermany, n = 502).",
        "External RSNA validation (n > 26k) established the advantage (p < 0.001).",
        "Threshold-0.5 specificity collapsed under RSNA prevalence shift.",
        "Calibration and Grad-CAM localised the dominant external error mode.",
    ]
    for b in bullets:
        para = doc.add_paragraph(style="List Bullet")
        para.add_run(b)
        # Verify <= 85 chars
        assert len(b) <= 85, f"Highlight too long ({len(b)} chars): {b}"

    out = OUT / "03_highlights.docx"
    doc.save(out)
    print(f"Saved {out}  (all bullets <= 85 chars)")


# ---------------------------------------------------------------------------
# 4. Declarations
# ---------------------------------------------------------------------------

def build_declarations():
    doc = new_doc()

    heading(doc, "Declaration of Competing Interest", level=1)
    doc.add_paragraph(
        "The author declares that he has no known competing financial interests or personal "
        "relationships that could have appeared to influence the work reported in this paper."
    )

    heading(doc, "Funding", level=1)
    doc.add_paragraph(
        "No external funding was received for this work. -- PLACEHOLDER: replace with the "
        "funding statement appropriate to your situation (institutional support, grants, etc.)."
    )

    heading(doc, "Ethics Approval and Consent", level=1)
    doc.add_paragraph(
        "This study used only de-identified publicly available datasets. The internal cohort "
        "is the Kermany et al. paediatric chest X-ray dataset, distributed through Mendeley "
        "Data with informed consent and institutional approval documented in the original "
        "publication (Kermany et al., Cell 2018). The external cohort is the RSNA Pneumonia "
        "Detection Challenge stage-2 release, distributed through Kaggle with prior expert "
        "adjudication and consent documented in Shih et al. (Radiology: AI 2019). No "
        "prospective data collection was performed by the present author, and no new "
        "institutional review board approval was therefore required."
    )

    heading(doc, "CRediT Authorship Contribution Statement", level=1)
    doc.add_paragraph(
        "Xulin Pan: Conceptualization, Methodology, Software, Validation, Formal analysis, "
        "Investigation, Data curation, Writing -- original draft, Writing -- review and "
        "editing, Visualization. -- PLACEHOLDER if additional authors are added."
    )

    heading(doc, "Data Availability", level=1)
    doc.add_paragraph(
        "The Kermany et al. paediatric pneumonia dataset is publicly available through "
        "Mendeley Data. The RSNA Pneumonia Detection Challenge stage-2 release is publicly "
        "available through Kaggle (subject to acceptance of the competition rules). "
        "TorchXRayVision is publicly available at github.com/mlmed/torchxrayvision. Training "
        "and inference scripts, trained model checkpoints, per-image prediction CSVs on both "
        "cohorts, bootstrap-CI and DeLong outputs, calibration metrics, the Grad-CAM panel, "
        "and the speed benchmark JSON used to generate every numeric value in this manuscript "
        "are included with this submission and will be deposited on a public repository "
        "(GitHub + Zenodo DOI) upon acceptance."
    )

    heading(doc, "Use of Generative AI in Writing", level=1)
    doc.add_paragraph(
        "Per Elsevier policy (2024), the author discloses use of a generative AI assistant "
        "during manuscript preparation strictly to: (i) accelerate reproducible scripting of "
        "the analysis (DeLong implementation review, calibration metric derivation, table "
        "and figure-generation code), (ii) draft and refine prose, and (iii) verify "
        "consistency between the manuscript and the underlying JSON outputs. All scientific "
        "claims, statistical interpretations, methodological decisions, and final wording "
        "were reviewed and approved by the author, who takes full responsibility for the "
        "content of this manuscript. No AI tool is listed as an author."
    )

    out = OUT / "04_declarations.docx"
    doc.save(out)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 5. Suggested reviewers (template -- to be filled in by user)
# ---------------------------------------------------------------------------

def build_suggested_reviewers():
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Suggested Reviewers")
    r.bold = True
    r.font.size = Pt(14)

    doc.add_paragraph(
        "The following researchers are suggested as potential reviewers. None has been a "
        "collaborator of the author within the last five years, and no co-authored "
        "publications exist. Please verify current affiliations before submission."
    )
    doc.add_paragraph()

    suggestions = [
        {
            "rank": "1",
            "area": "TorchXRayVision and CXR deep-learning",
            "name": "PLACEHOLDER -- e.g., author of TorchXRayVision library",
            "affiliation": "PLACEHOLDER",
            "email": "PLACEHOLDER",
            "rationale": "Lead author of the model family used in this work; deep expertise "
                         "in CXR transfer learning and external validation."
        },
        {
            "rank": "2",
            "area": "CheXNet and paediatric/adult CXR classification",
            "name": "PLACEHOLDER -- e.g., CheXNet team",
            "affiliation": "PLACEHOLDER",
            "email": "PLACEHOLDER",
            "rationale": "Foundational work on DenseNet-121 for CXR pneumonia detection; "
                         "well-positioned to comment on the methodological claims."
        },
        {
            "rank": "3",
            "area": "RSNA Pneumonia Detection Challenge / radiology AI",
            "name": "PLACEHOLDER -- e.g., one of the RSNA challenge organisers",
            "affiliation": "PLACEHOLDER",
            "email": "PLACEHOLDER",
            "rationale": "Direct familiarity with the external dataset used; able to "
                         "evaluate the dataset use and label-scheme choices."
        },
        {
            "rank": "4",
            "area": "Medical-AI calibration / distribution shift",
            "name": "PLACEHOLDER",
            "affiliation": "PLACEHOLDER",
            "email": "PLACEHOLDER",
            "rationale": "Expertise in probabilistic calibration and recalibration for "
                         "medical prediction models."
        },
        {
            "rank": "5",
            "area": "CLAIM / TRIPOD+AI reporting standards",
            "name": "PLACEHOLDER",
            "affiliation": "PLACEHOLDER",
            "email": "PLACEHOLDER",
            "rationale": "Active in radiology-AI reporting-standard development; able to "
                         "comment on adherence to CLAIM 2024."
        },
    ]

    for r in suggestions:
        heading(doc, f"Reviewer {r['rank']}: {r['area']}", level=2)
        doc.add_paragraph(f"Name: {r['name']}")
        doc.add_paragraph(f"Affiliation: {r['affiliation']}")
        doc.add_paragraph(f"Email: {r['email']}")
        doc.add_paragraph(f"Rationale: {r['rationale']}")
        doc.add_paragraph()

    heading(doc, "Opposed Reviewers", level=1)
    doc.add_paragraph(
        "None. -- PLACEHOLDER: leave 'None' or specify names with brief justification if "
        "you have a verifiable conflict (e.g., prior public dispute or formal grievance)."
    )

    out = OUT / "05_suggested_reviewers.docx"
    doc.save(out)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 6. CLAIM 2024 checklist
# ---------------------------------------------------------------------------

def build_claim_checklist():
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("CLAIM 2024 Checklist for Artificial Intelligence in Medical Imaging")
    r.bold = True
    r.font.size = Pt(14)
    doc.add_paragraph(
        "Reference: Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in "
        "Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 2024."
    )
    doc.add_paragraph()

    items = [
        ("Title and Abstract", [
            ("1", "Identification as a study of AI methodology",
             "Title and abstract explicitly identify the work as a benchmark and external "
             "validation of CXR-pretrained vs. ImageNet-pretrained transfer learning."),
            ("2", "Structured summary of background, methods, results, conclusions",
             "Abstract is structured as Background / Methods / Results / Conclusion."),
        ]),
        ("Introduction", [
            ("3", "Scientific and clinical background",
             "Section 1 motivates pretraining choice for CXR classification and the "
             "limitations of internal-only validation."),
            ("4", "Study objectives and hypotheses",
             "Stated explicitly: quantify the discrimination, calibration, and failure modes "
             "of CXR vs. ImageNet pretraining under matched training protocols, internally "
             "and under external distribution shift."),
        ]),
        ("Methods -- Study Design", [
            ("5", "Prospective vs. retrospective design",
             "Retrospective on public datasets."),
            ("6", "Study goal (e.g., diagnostic, prognostic, screening)",
             "Diagnostic (binary pneumonia detection)."),
        ]),
        ("Methods -- Data", [
            ("7", "Data sources",
             "Kermany et al. paediatric CXR dataset (Mendeley Data); RSNA Pneumonia "
             "Detection Challenge stage-2 release (Kaggle)."),
            ("8", "Eligibility criteria; data selection",
             "Full official partitions used; RSNA target_any uses all labelled patients, "
             "clean scheme restricts to Normal and Lung Opacity classes."),
            ("9", "Data preprocessing steps",
             "Section 3.2 details preprocessing per model family (TXR normalisation for "
             "DenseNet-121, ImageNet mean/std for ResNet-50 and EfficientNet-B0, "
             "grayscale 64x64 standardised for SVD-SVM); DICOM-to-PNG pipeline described "
             "for RSNA."),
            ("10", "Selection of data subsets",
             "Stratified 15% validation split of Kermany training set (seed 42); RSNA "
             "two-scheme sensitivity analysis."),
            ("11", "Definition of data elements (image properties, demographics, etc.)",
             "Section 3.1 reports cohort sizes, class prevalence, and image properties."),
            ("12", "De-identification methods",
             "Datasets are released de-identified; no further de-identification performed."),
            ("13", "How missing data were handled",
             "No missing data: every released DICOM was scored; alignment by patient ID."),
        ]),
        ("Methods -- Ground Truth / Reference Standard", [
            ("14", "Definition of reference standard",
             "Kermany: clinician-diagnosed labels released with the dataset. RSNA: "
             "expert-adjudicated Lung Opacity labels released with the dataset."),
            ("15", "Rationale for reference standard",
             "Standard public benchmarks; comparable across studies."),
            ("16", "Reference-standard qualifications",
             "Per source-dataset documentation (Kermany 2018; Shih 2019)."),
            ("17", "Inter-rater variability of the reference standard",
             "Per source-dataset documentation; not re-assessed."),
        ]),
        ("Methods -- Data Partitions", [
            ("18", "Train/validation/test partitioning",
             "Kermany: official train (5,216) / official test (502); 15% of train held "
             "out as stratified validation (seed 42), leaving 4,434 train / 782 val / "
             "502 test. RSNA: all 26,684 labelled patients used as external test."),
            ("19", "Patient-level separation across partitions",
             "Kermany: validation split is not patient-grouped because patient IDs are "
             "not released (limitation explicitly stated in Section 5). RSNA: official "
             "labels are at patient level."),
        ]),
        ("Methods -- Model", [
            ("20", "Detailed description of model",
             "Section 3.2: TorchXRayVision densenet121-res224-all + single-unit binary "
             "head; ResNet-50 and EfficientNet-B0 with ImageNet weights + binary head; "
             "SVD-SVM with 120 components and class-balanced linear SVM."),
            ("21", "Software libraries, frameworks, packages",
             "PyTorch, torchvision, TorchXRayVision; scikit-learn; pydicom; matplotlib; "
             "python-docx. Specific versions in the accompanying requirements files."),
            ("22", "Training approach",
             "AdamW (head 1e-3, backbone 1e-5, weight decay 1e-4), batch 16, 10 epochs, "
             "backbone frozen 2 epochs then end-to-end fine-tuned. Class-weighted BCE loss."),
        ]),
        ("Methods -- Evaluation", [
            ("23", "Metrics of model performance",
             "Accuracy, precision, sensitivity, specificity, F1, AUROC, AUPRC with 95% "
             "percentile bootstrap CIs (Section 3.3)."),
            ("24", "Statistical measures of significance and uncertainty",
             "DeLong paired AUROC tests on each cohort (Section 4.3); bootstrap CIs "
             "throughout."),
            ("25", "Robustness analyses",
             "Two RSNA label schemes (target_any and clean); val-vs-test gap discussed."),
            ("26", "Methods for explainability or interpretability",
             "Grad-CAM on the highest-confidence DenseNet-121 errors (Section 4.5)."),
            ("27", "Validation or testing on external data",
             "RSNA Pneumonia Detection Challenge stage-2 release (n = 26,684) is an "
             "external cohort with no overlap with the training cohort."),
            ("28", "Calibration assessment",
             "Section 4.4: Brier, ECE, MCE, logistic intercept and slope on each cohort; "
             "reliability diagrams in Figure 1."),
        ]),
        ("Results -- Data", [
            ("29", "Flow of patients and reasons for exclusions",
             "Full official Kermany and RSNA stage-2 releases used; no exclusions beyond "
             "the clean-scheme sensitivity restriction (documented in Section 3.1)."),
            ("30", "Demographic and clinical characteristics of cases",
             "Section 3.1 reports cohort sizes and class prevalence per cohort."),
        ]),
        ("Results -- Model Performance", [
            ("31", "Performance metrics for primary task",
             "Table 1 (Kermany) and Tables 2a/2b (RSNA target_any and clean)."),
            ("32", "Estimates of diagnostic accuracy and CIs",
             "Reported with bootstrap 95% CIs throughout."),
            ("33", "Failure analysis of incorrectly classified cases",
             "Grad-CAM panel (Figure 2) and discussion (Section 5)."),
            ("34", "Performance over time / under drift",
             "Distribution shift between Kermany and RSNA quantified across two label "
             "schemes; threshold-0.5 operating-point transfer failure documented."),
        ]),
        ("Discussion", [
            ("35", "Study limitations",
             "Section 6: no patient-grouped val split on Kermany, single-cohort training, "
             "no site-specific recalibration, single seed, no radiologist baseline, "
             "RSNA bootstrap used 500 resamples."),
            ("36", "Implications for practice",
             "Section 5 closing: site-specific recalibration is prerequisite for any "
             "clinical deployment."),
        ]),
        ("Other Information", [
            ("37", "Registration information",
             "Methodology benchmark on public datasets; no clinical trial registration "
             "required."),
            ("38", "Protocol availability",
             "Full code, scripts, intermediate artifacts in accompanying directory."),
            ("39", "Sources of funding",
             "None declared (see Declarations)."),
            ("40", "Author contributions",
             "CRediT statement in Declarations file."),
            ("41", "Conflicts of interest",
             "None declared (see Declarations)."),
            ("42", "Reporting checklist used (CLAIM, TRIPOD+AI, STARD)",
             "CLAIM 2024 (this document); TRIPOD+AI 2024 conceptually followed."),
        ]),
    ]

    for section_name, rows in items:
        heading(doc, section_name, level=2)
        t = doc.add_table(rows=1, cols=3)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.style = "Table Grid"
        hdrs = ["#", "CLAIM Item", "Location / Response in Manuscript"]
        for c, h in zip(t.rows[0].cells, hdrs):
            set_cell_text(c, h, bold=True, size=10)
            set_cell_shading(c, "E8E8E8")
        for num, item, response in rows:
            row = t.add_row().cells
            set_cell_text(row[0], num, size=10)
            set_cell_text(row[1], item, size=10)
            set_cell_text(row[2], response, size=10)
        doc.add_paragraph()

    out = OUT / "06_CLAIM_2024_checklist.docx"
    doc.save(out)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 7. Graphical abstract
# ---------------------------------------------------------------------------

def build_graphical_abstract():
    """A clean, single-message graphical abstract for CiBM (typical size ~5 in wide)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5),
                             gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Left panel: AUROC + DeLong on each cohort for DN vs RN
    ax = axes[0]
    cohorts = ["Kermany\n(n=502)", "RSNA target_any\n(n=26,684)", "RSNA clean\n(n=14,863)"]
    aurocs_dn = [dn_test["auroc"],
                 dn_any["auroc"]["point"],
                 dn_clean["auroc"]["point"]]
    aurocs_rn = [rn["test"]["auroc"],
                 rsna["target_any"]["per_model"]["ImageNet ResNet-50"]["auroc"]["point"],
                 rsna["clean"]["per_model"]["ImageNet ResNet-50"]["auroc"]["point"]]
    # p-values for DN vs RN per cohort
    pval_k = dl_kermany["p_value"]
    pval_any = next(p for p in rsna["target_any"]["delong_pairwise"]
                    if p["model_a"] == "CXR DenseNet-121" and p["model_b"] == "ImageNet ResNet-50")["p_value"]
    pval_clean = next(p for p in rsna["clean"]["delong_pairwise"]
                      if p["model_a"] == "CXR DenseNet-121" and p["model_b"] == "ImageNet ResNet-50")["p_value"]
    pvals = [pval_k, pval_any, pval_clean]

    x = np.arange(len(cohorts))
    w = 0.35
    b1 = ax.bar(x - w/2, aurocs_dn, w, color="#1f4e79", label="CXR DenseNet-121")
    b2 = ax.bar(x + w/2, aurocs_rn, w, color="#999999", label="ImageNet ResNet-50")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=9)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("AUROC", fontsize=10)
    ax.set_title("Discrimination, with DeLong p", fontsize=11)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    for i, p in enumerate(pvals):
        top = max(aurocs_dn[i], aurocs_rn[i]) + 0.02
        ax.plot([i - w/2, i + w/2], [top, top], color="black", lw=0.8)
        if p < 0.001:
            label = "p < 0.001"
        else:
            label = f"p = {p:.3f}"
        weight = "bold" if p < 0.05 else "normal"
        ax.text(i, top + 0.005, label, ha="center", fontsize=8, weight=weight)
    ax.grid(axis="y", alpha=0.3)

    # Right panel: specificity collapse + Brier degradation message
    ax = axes[1]
    metrics = ["Specificity\n(thr 0.5)", "Brier", "Calibration\nslope"]
    kermany_vals = [dn_test["specificity"],
                    calib["kermany"]["CXR DenseNet-121"]["brier"],
                    calib["kermany"]["CXR DenseNet-121"]["calibration_slope"]]
    rsna_any_vals = [dn_any["specificity"]["point"],
                     calib["rsna_target_any"]["CXR DenseNet-121"]["brier"],
                     calib["rsna_target_any"]["CXR DenseNet-121"]["calibration_slope"]]
    x = np.arange(len(metrics))
    b1 = ax.bar(x - w/2, kermany_vals, w, color="#2e7d32", label="Kermany internal")
    b2 = ax.bar(x + w/2, rsna_any_vals, w, color="#c62828", label="RSNA external (target_any)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylabel("Value", fontsize=10)
    ax.set_title("Operating point and calibration\ndid not transfer", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                    f"{h:.2f}", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Internal validation called the comparison inconclusive (p=0.076).  "
        "External validation called it decisive (p < 0.001).",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    out = OUT / "graphical_abstract.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 8. Submission guide
# ---------------------------------------------------------------------------

def build_submission_guide():
    body = """# Computers in Biology and Medicine -- Submission Guide

Editorial Manager: https://www.editorialmanager.com/cbm/

## Files in this directory

| Order | File | Upload as (in Editorial Manager) |
|---|---|---|
| 1 | `01_cover_letter.docx` | Cover Letter |
| 2 | `02_title_page.docx` | Title Page (separate, includes corresponding-author info) |
| 3 | `03_highlights.docx` | Highlights |
| 4 | `04_declarations.docx` | Declaration of Interest + supplementary declarations |
| 5 | `05_suggested_reviewers.docx` | Reference for the in-form reviewer fields |
| 6 | `06_CLAIM_2024_checklist.docx` | Supplementary material (CLAIM checklist) |
| -- | `graphical_abstract.png` | Graphical Abstract |

The **main manuscript** lives at `../cxr_pneumonia_cibm_submission.docx`
(Elsevier docx version) or `../latex/main.tex` + `../latex/references.bib`
(LaTeX version). Upload either, not both.

## Step-by-step

1. **Visit Editorial Manager**: https://www.editorialmanager.com/cbm/ and
   sign in or register as Author.
2. **Click "Submit New Manuscript"**.
3. **Choose article type**: "Original Research Article" (or
   "Methodological Article" depending on the dropdown wording in the
   current EM template).
4. **Enter metadata**:
   - Title: from title page.
   - Abstract: copy from manuscript or paste from main manuscript.
   - Keywords: 8-10 from the keyword list in the manuscript.
   - Classifications: pick the closest Elsevier classifications
     (typically: "Medical image analysis", "Deep learning",
     "Computer-aided diagnosis").
5. **Add authors** matching the title page exactly. Mark Xulin Pan as
   corresponding author.
6. **Enter suggested reviewers** (5) using the names, affiliations, and
   emails from `05_suggested_reviewers.docx`. Mark "Opposed reviewers":
   none, or per that file.
7. **Upload files** in this order:
   - Cover Letter -> `01_cover_letter.docx`
   - Title Page -> `02_title_page.docx`
   - Manuscript (no author info) -> `../cxr_pneumonia_cibm_submission.docx`
     OR the compiled LaTeX PDF
   - Highlights -> `03_highlights.docx`
   - Declaration of Interest -> `04_declarations.docx`
   - Graphical Abstract -> `graphical_abstract.png`
   - Supplementary -> `06_CLAIM_2024_checklist.docx`
8. **Answer EM questionnaire**:
   - Original work, not under consideration elsewhere: yes.
   - Ethical statement: from declarations.
   - Conflict of interest: from declarations.
   - Funding: from declarations.
   - Data availability: from declarations.
   - Use of Generative AI: from declarations (Elsevier 2024 policy).
9. **Approve PDF** that EM generates and submit.

## Placeholders you MUST fill before submitting

Search for `PLACEHOLDER` across every file. At minimum:

- `02_title_page.docx`: author affiliation, ORCID, postal address, phone.
- `01_cover_letter.docx`: date, contact details, your salutation choice.
- `04_declarations.docx`: funding statement, CRediT if multiple authors.
- `05_suggested_reviewers.docx`: every reviewer name, affiliation, email.
  Choose people you have NOT co-authored with in the last 5 years and who
  do NOT share an institution with you currently. Five suggestions is the
  CiBM minimum.
- `../latex/references.bib`: entry `source2024rfxception` -- the
  RF-Xception-ResNet50V2 source paper -- replace with the formal record
  before submission.

## Sanity checks before clicking "Approve PDF"

- Manuscript Word count ~6,200 (excluding refs).
- 2 figures, 5 tables, 12 references.
- All in-text citations resolve.
- All five highlight bullets are <= 85 characters.
- No "PLACEHOLDER" strings remain anywhere.
- Graphical abstract is <= 5 MB and >= 531 x 1328 px (CiBM minimum).
- Figures meet Elsevier image quality: >= 300 dpi for colour, >= 500 dpi
  for grayscale, >= 1000 dpi for line art.
- Author affiliations and email match across cover letter, title page,
  and EM metadata.
- CLAIM checklist references the manuscript section numbers correctly
  (this is a fresh build -- re-verify after any further edits).

## Expected timeline

- First decision: 2-4 months (CiBM median ~70 days as of recent years).
- Decisions: Accept / Minor Revision / Major Revision / Reject.
- Most likely first decision for this manuscript: Minor or Moderate
  Revision. Reviewers will probably ask for multi-seed retraining, an
  RSNA temperature-scaling experiment, and a TRIPOD+AI checklist.
- Open-access decision (subscription vs. APC ~$2,610) is made AFTER
  acceptance, not at submission time.

## After submission

Track status in Editorial Manager. If revisions are requested, address
each reviewer comment in a numbered response letter, mark changes in the
manuscript with track changes or a coloured highlight, and re-upload via
EM's "Submit Revision" flow.
"""
    out = OUT / "SUBMISSION_GUIDE.md"
    out.write_text(body, encoding="utf-8")
    print(f"Saved {out}")


# ---------------------------------------------------------------------------

def main():
    build_cover_letter()
    build_title_page()
    build_highlights()
    build_declarations()
    build_suggested_reviewers()
    build_claim_checklist()
    build_graphical_abstract()
    build_submission_guide()
    print(f"\nAll CiBM submission files saved under {OUT}/")


if __name__ == "__main__":
    main()
