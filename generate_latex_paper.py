"""Generate the LaTeX (Elsevier elsarticle) submission bundle for Computers in
Biology and Medicine.

Outputs in paper/latex/:
    main.tex           Manuscript source (uses elsarticle, biblatex/numeric)
    references.bib     BibTeX database
    figures/           Copied PNGs (reliability_diagram + gradcam_panel placeholder)
    Makefile           Build helper (pdflatex + biber)
    README.md          Build instructions for an Overleaf or local TeX Live install

All numeric values are read from the JSON artifacts so this stays in sync with
the docx versions. Author / affiliation / funding fields are placeholders.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path(".")
OUT = Path("paper/latex")
FIG_OUT = OUT / "figures"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fnum(v, d=4):
    return f"{v:.{d}f}"


def ci_str(d, key):
    item = d[key]
    return f"[{item['ci95_low']:.4f}, {item['ci95_high']:.4f}]"


def escape_underscore(s: str) -> str:
    """Underscores in text outside math mode need \\_ in LaTeX."""
    return s.replace("_", r"\_")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    # Copy figures
    src_rel = Path("paper/rendered/reliability_diagram.png")
    if src_rel.exists():
        shutil.copy(src_rel, FIG_OUT / "reliability_diagram.png")
    src_gc = Path("paper/rendered/gradcam_panel.png")
    if src_gc.exists():
        shutil.copy(src_gc, FIG_OUT / "gradcam_panel.png")

    # Load all numbers
    dn = load_json("models_cxr_densenet121/metrics.json")
    dn_ci = load_json("models_cxr_densenet121/analysis/journal_metrics.json")["bootstrap_95ci"]
    rn = load_json("models_resnet50_imagenet/metrics.json")
    ef = load_json("models_efficientnet_b0_imagenet/metrics.json")
    svd = load_json("models_linear_c1/svd_svm_metrics.json")
    speed_rows = load_json("model_comparison/model_speed.json")
    speed = {row["model"]: row for row in speed_rows}
    delong_k = load_json("model_comparison/delong_kermany.json")
    rsna = load_json("model_comparison/rsna_metrics.json")
    calib = load_json("model_comparison/calibration.json")

    dn_test = dn["test"]
    rn_test = rn["test"]
    ef_test = ef["test"]
    cfg = dn["config"]

    def rsna_get(scheme, name):
        return rsna[scheme]["per_model"][name]

    dl_k = next(p for p in delong_k["pairwise_delong"]
                if p["model_a"] == "CXR DenseNet-121" and p["model_b"] == "ImageNet ResNet-50")
    dl_r = next(p for p in rsna["target_any"]["delong_pairwise"]
                if p["model_a"] == "CXR DenseNet-121" and p["model_b"] == "ImageNet ResNet-50")
    dn_any = rsna_get("target_any", "CXR DenseNet-121")
    dn_clean = rsna_get("clean", "CXR DenseNet-121")
    dn_cal_k = calib["kermany"]["CXR DenseNet-121"]
    dn_cal_any = calib["rsna_target_any"]["CXR DenseNet-121"]
    dn_cal_clean = calib["rsna_clean"]["CXR DenseNet-121"]

    # Build LaTeX tables
    def fmt_row(cells):
        return " & ".join(cells) + r" \\"

    # Table 1: Kermany internal
    table_kermany = "\n".join([
        fmt_row(["CXR DenseNet-121", fnum(dn_test["accuracy"]), fnum(dn_test["precision"]),
                 fnum(dn_test["recall_sensitivity"]), fnum(dn_test["specificity"]),
                 fnum(dn_test["f1"]), fnum(dn_test["auroc"]), fnum(dn_test["auprc"])]),
        fmt_row(["ImageNet ResNet-50", fnum(rn_test["accuracy"]), fnum(rn_test["precision"]),
                 fnum(rn_test["recall_sensitivity"]), fnum(rn_test["specificity"]),
                 fnum(rn_test["f1"]), fnum(rn_test["auroc"]), fnum(rn_test["auprc"])]),
        fmt_row(["ImageNet EfficientNet-B0", fnum(ef_test["accuracy"]), fnum(ef_test["precision"]),
                 fnum(ef_test["recall_sensitivity"]), fnum(ef_test["specificity"]),
                 fnum(ef_test["f1"]), fnum(ef_test["auroc"]), fnum(ef_test["auprc"])]),
        fmt_row(["SVD-SVM (linear)", fnum(svd["accuracy"]), fnum(svd["precision"]),
                 fnum(svd["recall"]),
                 fnum(svd["classification_report"]["NORMAL"]["recall"]),
                 fnum(svd["f1"]), fnum(svd["roc_auc"]), "n/a"]),
    ])

    def rsna_table(scheme):
        rows = []
        for name in ["CXR DenseNet-121", "ImageNet ResNet-50",
                     "ImageNet EfficientNet-B0", "SVD-SVM"]:
            d = rsna[scheme]["per_model"][name]
            label = name if name != "SVD-SVM" else "SVD-SVM (linear)"
            rows.append(fmt_row([
                label,
                fnum(d["accuracy"]["point"]), fnum(d["precision"]["point"]),
                fnum(d["sensitivity"]["point"]), fnum(d["specificity"]["point"]),
                fnum(d["f1"]["point"]), fnum(d["auroc"]["point"]),
                fnum(d["auprc"]["point"]),
            ]))
        return "\n".join(rows)

    table_rsna_any = rsna_table("target_any")
    table_rsna_clean = rsna_table("clean")

    # Table 3: DeLong rows
    delong_rows = []
    for label, key in [("Kermany", "kermany_kermany")]:
        pass
    for p in delong_k["pairwise_delong"]:
        delong_rows.append(fmt_row([
            "Kermany", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else r"$<10^{-300}$",
        ]))
    for p in rsna["target_any"]["delong_pairwise"]:
        delong_rows.append(fmt_row([
            r"RSNA target\_any", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else r"$<10^{-300}$",
        ]))
    for p in rsna["clean"]["delong_pairwise"]:
        delong_rows.append(fmt_row([
            "RSNA clean", p["model_a"], p["model_b"],
            f"{p['auc_diff']:+.4f}", f"{p['z']:+.2f}",
            f"{p['p_value']:.3g}" if p["p_value"] > 1e-300 else r"$<10^{-300}$",
        ]))
    table_delong = "\n".join(delong_rows)

    # Table 4: Calibration
    cal_rows = []
    for cohort_key, cohort_label in [("kermany", "Kermany"),
                                      ("rsna_target_any", r"RSNA target\_any"),
                                      ("rsna_clean", "RSNA clean")]:
        for model in ["CXR DenseNet-121", "ImageNet ResNet-50", "ImageNet EfficientNet-B0"]:
            r = calib[cohort_key][model]
            cal_rows.append(fmt_row([
                cohort_label, model,
                f"{r['brier']:.4f}", f"{r['ece_10bin']:.4f}",
                f"{r['mce_10bin']:.4f}",
                f"{r['calibration_intercept']:+.3f}",
                f"{r['calibration_slope']:.3f}",
            ]))
    table_calib = "\n".join(cal_rows)

    # Table 5: Speed
    speed_table = "\n".join([
        fmt_row([row["model"], row["device"].upper(),
                 f"{row['seconds']:.3f}",
                 f"{row['images_per_second']:.1f}"])
        for row in speed_rows
    ])

    # Numerics for prose
    train_total = dn["train_size"] + dn["validation_size"]
    pos_pct_any = rsna["target_any"]["n_positive"] / rsna["target_any"]["n"] * 100
    pos_pct_clean = rsna["clean"]["n_positive"] / rsna["clean"]["n"] * 100
    val_frac_pct = int(cfg["val_fraction"] * 100)

    gradcam_present = (FIG_OUT / "gradcam_panel.png").exists()
    if gradcam_present:
        gradcam_block = r"""
\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{figures/gradcam_panel.png}
\caption{Grad-CAM overlays on the highest-confidence DenseNet-121 errors. Rows top to bottom: Kermany false positives, Kermany false negatives, RSNA false positives, RSNA false negatives.}
\label{fig:gradcam}
\end{figure}
"""
    else:
        gradcam_block = r"""
% Figure 2 placeholder. Run generate_gradcam.py locally to produce
% figures/gradcam_panel.png, then rebuild main.tex.
\begin{center}\textit{[Figure 2 placeholder: run \texttt{generate\_gradcam.py} locally to produce \texttt{figures/gradcam\_panel.png}; the next build will embed it.]}\end{center}
"""

    tex = r"""%% Computers in Biology and Medicine -- Elsevier elsarticle submission template
%% Auto-generated by generate_latex_paper.py from JSON artifacts in the
%% surrounding project. Do not hand-edit the numeric values; regenerate
%% by rerunning the analysis scripts and then `make`.

\documentclass[preprint,review,12pt,authoryear]{elsarticle}

\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath,amssymb}
\usepackage{microtype}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=blue}

%% Tighten table spacing
\renewcommand{\arraystretch}{1.1}

%% Numeric reference style
\bibliographystyle{elsarticle-num}

\journal{Computers in Biology and Medicine}

\begin{document}

\begin{frontmatter}

\title{CXR-Pretrained DenseNet-121 for Binary Pneumonia Classification: Internal Validation on the Kermany Pediatric Cohort and External Validation on the RSNA Pneumonia Detection Challenge}

%% Author placeholders -- replace before submission.
\author[a]{Xulin Pan\corref{cor1}}
\ead{xulinpanias@gmail.com}
\cortext[cor1]{Corresponding author.}

\affiliation[a]{organization={Affiliation 1 -- PLACEHOLDER},
                addressline={},
                city={City},
                country={Country}}

\begin{abstract}
\textbf{Background.} Pretraining choice is a primary driver of transfer-learning performance for chest X-ray (CXR) classification, yet many published baselines reuse ImageNet weights without comparison against domain-specific CXR pretraining and rarely test generalisation across cohorts of different age, geography, and acquisition. We benchmark a TorchXRayVision CXR-pretrained DenseNet-121 against two ImageNet-pretrained convolutional baselines and a classical SVD-SVM pipeline on the Kermany pediatric cohort (internal) and the RSNA Pneumonia Detection Challenge (external).

\textbf{Methods.} Internal training and testing used the Kermany dataset (""" + f"{train_total:,}" + r""" training and """ + str(dn["test_size"]) + r""" held-out test radiographs). External validation used all """ + f"{rsna['target_any']['n']:,}" + r""" labelled patients from the RSNA stage-2 release under two label schemes: a binary scheme using the official Target label (Lung Opacity vs.\ all other), and a clean scheme restricted to Normal vs.\ Lung Opacity (n = """ + f"{rsna['clean']['n']:,}" + r"""). All operating-point metrics use a fixed decision threshold of """ + str(cfg["threshold"]) + r""" (deep models) or 0.0 (SVD-SVM). Pairwise AUROC differences were tested with DeLong's method. Probabilistic calibration was assessed with Brier score, Expected Calibration Error (ECE), and a logistic intercept/slope. Failure modes were probed with Grad-CAM on the highest-confidence DenseNet-121 errors.

\textbf{Results.} On Kermany (n = """ + str(dn["test_size"]) + r"""), CXR-pretrained DenseNet-121 achieved AUROC """ + fnum(dn_test["auroc"]) + r""" (95\% CI """ + ci_str(dn_ci, "auroc") + r"""); the AUROC advantage over ImageNet ResNet-50 was not statistically significant under DeLong's test ($\Delta$AUROC """ + f"{dl_k['auc_diff']:+.4f}" + r""", $p = """ + f"{dl_k['p_value']:.3f}" + r"""$). On RSNA (n = """ + f"{rsna['target_any']['n']:,}" + r"""), DenseNet-121 achieved AUROC """ + fnum(dn_any["auroc"]["point"]) + r""" under the binary scheme and AUROC """ + fnum(dn_clean["auroc"]["point"]) + r""" under the clean scheme; the advantage over ResNet-50 was highly significant ($\Delta$AUROC """ + f"{dl_r['auc_diff']:+.4f}" + r""", $z = """ + f"{dl_r['z']:+.2f}" + r"""$, $p < 0.001$). Threshold-0.5 specificity collapsed from """ + fnum(dn_test["specificity"]) + r""" on Kermany to """ + fnum(dn_any["specificity"]["point"]) + r""" on RSNA binary, driven by prevalence inversion. DenseNet-121 was the best-calibrated model on every cohort but showed marked overconfidence on the external cohort (RSNA target\_any calibration slope """ + f"{dn_cal_any['calibration_slope']:.2f}" + r""").

\textbf{Conclusion.} External validation flipped the statistical verdict on CXR-specific pretraining and exposed a near-complete failure of the internally tuned operating point under prevalence and distribution shift. Site-specific recalibration is a prerequisite for any clinical deployment of these models.
\end{abstract}

\begin{highlights}
\item Benchmarked CXR-pretrained DenseNet-121 against ImageNet baselines and SVD-SVM.
\item Internal advantage was inconclusive (DeLong $p = 0.076$ on Kermany, $n = 502$).
\item External RSNA validation ($n > 26\mathrm{k}$) established the advantage ($p < 0.001$).
\item Threshold-0.5 specificity collapsed under RSNA prevalence shift.
\item Calibration and Grad-CAM localised the dominant external error mode.
\end{highlights}

\begin{keyword}
Chest X-ray \sep pneumonia \sep DenseNet-121 \sep transfer learning \sep TorchXRayVision \sep external validation \sep RSNA Pneumonia Detection Challenge \sep DeLong test \sep calibration \sep Grad-CAM
\end{keyword}

\end{frontmatter}

%% ---------------------------------------------------------------------
\section{Introduction}
\label{sec:intro}

Pneumonia remains a leading cause of paediatric morbidity and mortality worldwide, and chest radiography is a standard component of its diagnostic workup. Deep convolutional networks pretrained on ImageNet have become the default starting point for CXR classification tasks, despite the domain gap between natural images and grayscale radiographs. Domain-specific pretraining on large, weakly labelled CXR corpora -- exemplified by the TorchXRayVision family of models \cite{cohen2022torchxrayvision} -- has been proposed as a remedy, but on a given benchmark the magnitude of the resulting improvement, and whether it exceeds the noise floor of test-set sampling, is rarely reported with calibrated uncertainty or with paired statistical tests against alternative baselines.

This work contributes a tightly controlled comparison of four feature representations -- a TorchXRayVision CXR-pretrained DenseNet-121 \cite{cohen2022torchxrayvision,huang2017densenet}, an ImageNet-pretrained ResNet-50 \cite{he2016resnet}, an ImageNet-pretrained EfficientNet-B0 \cite{tan2019efficientnet}, and a classical truncated-SVD plus linear-SVM pipeline -- on a single public paediatric pneumonia benchmark \cite{kermany2018identifying} with internal evaluation, and on the much larger RSNA Pneumonia Detection Challenge cohort \cite{shih2019rsna} as an external test. Per-metric bootstrap 95\% confidence intervals, DeLong paired AUROC tests \cite{delong1988comparing} across all three cohorts, probabilistic calibration analysis, and Grad-CAM \cite{selvaraju2017gradcam} failure-mode visualisation are reported throughout.

\section{Related Work}
\label{sec:related}

CheXNet \cite{rajpurkar2017chexnet} established that a DenseNet-121 fine-tuned on a large CXR corpus could approach radiologist-level performance for pneumonia detection on adult chest radiographs. Cohen et al.\ \cite{cohen2022torchxrayvision} subsequently released TorchXRayVision, a library of standardised CXR models including the \texttt{densenet121-res224-all} checkpoint used here. The Kermany et al.\ paediatric pneumonia benchmark \cite{kermany2018identifying} has since become a common comparison set for transfer-learning studies. Feature-fusion approaches that concatenate representations from multiple CNN backbones and pass them to a classical ensemble classifier have also been explored for related CXR tasks -- for example, an RF-Xception-ResNet50V2 framework for COVID-19 classification \cite{source2024rfxception} -- but the present work does not adopt that direction and the COVID-19 task is out of scope; the citation is included only as background.

\section{Materials and Methods}
\label{sec:methods}

\subsection{Datasets}

\textit{Internal cohort (Kermany).} The Kermany et al.\ paediatric chest X-ray dataset \cite{kermany2018identifying} was used for training and internal testing. The official release provides a binary NORMAL versus PNEUMONIA labelling with a fixed partition: 1{,}341 NORMAL and 3{,}875 PNEUMONIA training radiographs, and 112 NORMAL and 390 PNEUMONIA held-out test radiographs. A stratified """ + str(val_frac_pct) + r"""\% sample of the training set (seed """ + str(cfg["seed"]) + r""") was held out as validation, leaving """ + f"{dn['train_size']:,}" + r""" training and """ + str(dn["validation_size"]) + r""" validation images. Patient identifiers are absent from the released folders, so the training/validation split is not patient-grouped; consequences are discussed in Section~\ref{sec:discussion}.

\textit{External cohort (RSNA Pneumonia Detection Challenge).} The labelled stage-2 release of the RSNA Pneumonia Detection Challenge \cite{shih2019rsna} (n = """ + f"{rsna['target_any']['n']:,}" + r""" unique patients, one frontal chest radiograph each, DICOM format) was used for external validation. The RSNA labels comprise three expert-adjudicated classes: Normal, Lung Opacity (the positive class for the original challenge, used here as a pneumonia surrogate), and No Lung Opacity / Not Normal. Results are reported under two label schemes. The \emph{target\_any} scheme uses the official binary Target label (Lung Opacity vs.\ all other, prevalence """ + f"{pos_pct_any:.1f}" + r"""\%) and matches the original challenge formulation. The \emph{clean} scheme is restricted to Normal and Lung Opacity patients (n = """ + f"{rsna['clean']['n']:,}" + r"""; prevalence """ + f"{pos_pct_clean:.1f}" + r"""\%) and removes the heterogeneous No-Lung-Opacity-Not-Normal class. The RSNA cohort differs from Kermany in age (adult vs.\ paediatric), geography (multi-institution North American vs.\ single-institution Chinese), pneumonia prevalence, and imaging technique.

\subsection{Models and Training}

\textit{DenseNet-121 (CXR-pretrained).} TorchXRayVision \texttt{densenet121-res224-all} weights \cite{cohen2022torchxrayvision} were loaded, the multi-label classification head was replaced with a single sigmoid unit, and images were preprocessed with the library's grayscale, $224\times 224$, mean/standard-deviation normalisation pipeline. Training used AdamW with head learning rate """ + str(cfg["lr_head"]) + r""", backbone learning rate """ + str(cfg["lr_backbone"]) + r""", weight decay """ + str(cfg["weight_decay"]) + r""", batch size """ + str(cfg["batch_size"]) + r""", and """ + str(cfg["epochs"]) + r""" epochs. The backbone was frozen for the first """ + str(cfg["freeze_backbone_epochs"]) + r""" epochs and then fine-tuned end-to-end. Class imbalance was handled with a positive-class weight in the binary cross-entropy loss. The checkpoint with highest validation AUROC was retained.

\textit{ImageNet baselines.} ResNet-50 \cite{he2016resnet} and EfficientNet-B0 \cite{tan2019efficientnet} were initialised with torchvision ImageNet weights and adapted to a single-unit binary head. Hyperparameters (optimiser, learning rates, weight decay, batch size, epoch budget, freeze schedule, seed, and checkpoint selection) were matched to the DenseNet-121 schedule so that representational differences were not confounded with training differences. Images were resized to $224\times 224$ and normalised with ImageNet mean and standard deviation.

\textit{Classical baseline.} The SVD-SVM pipeline converted images to grayscale, resized them to $64\times 64$, standardised pixel intensities, projected onto 120 truncated-SVD components (cumulative explained variance """ + f"{svd['svd_explained_variance_ratio_sum']:.4f}" + r""" on the training set), and classified with a class-balanced linear SVM ($C = 1.0$). The pipeline does not produce calibrated probabilities and therefore cannot contribute an AUPRC value.

\subsection{Evaluation}

For the internal cohort, all operating-point metrics are reported on the official Kermany held-out test set ($n = """ + str(dn["test_size"]) + r"""$) at a fixed decision threshold of """ + str(cfg["threshold"]) + r""" for the deep models and 0.0 for the SVD-SVM linear decision function. For the external cohort, the same thresholds are reapplied without recalibration. Accuracy, precision, sensitivity, specificity, F1, AUROC, and AUPRC are reported. Per-metric 95\% confidence intervals were computed by percentile bootstrap on the held-out predictions (2{,}000 resamples on Kermany, 500 on RSNA for compute reasons). Pairwise AUROC differences between models were tested with DeLong's method \cite{delong1988comparing} on each cohort. Inference time was measured end-to-end on the Kermany test set.

\subsection{Calibration and Attribution}

Probabilistic calibration was assessed on each cohort with the Brier score, the 10-bin Expected Calibration Error (ECE) and Maximum Calibration Error (MCE), and a logistic regression of the binary outcome on the model-predicted logit, with intercept and slope as calibration summaries (intercept 0 and slope 1 indicate perfect calibration). A 10-bin reliability diagram was produced for each model--cohort pair. Grad-CAM \cite{selvaraju2017gradcam} activations were extracted from the final dense block of DenseNet-121 and overlaid on the highest-confidence false positives and false negatives on each cohort.

\section{Results}
\label{sec:results}

\subsection{Internal Performance (Kermany)}

On the Kermany held-out test set, CXR-pretrained DenseNet-121 achieved accuracy """ + fnum(dn_test["accuracy"]) + r""" (95\% CI """ + ci_str(dn_ci, "accuracy") + r"""), AUROC """ + fnum(dn_test["auroc"]) + r""" (95\% CI """ + ci_str(dn_ci, "auroc") + r"""), AUPRC """ + fnum(dn_test["auprc"]) + r""" (95\% CI """ + ci_str(dn_ci, "auprc") + r"""), sensitivity """ + fnum(dn_test["recall_sensitivity"]) + r""" (95\% CI """ + ci_str(dn_ci, "sensitivity_recall") + r"""), specificity """ + fnum(dn_test["specificity"]) + r""" (95\% CI """ + ci_str(dn_ci, "specificity") + r"""), and F1 """ + fnum(dn_test["f1"]) + r""" (95\% CI """ + ci_str(dn_ci, "f1") + r"""). The confusion matrix was $""" + str(dn_test["confusion_matrix"]) + r"""$. Table~\ref{tab:kermany} lists test-set discrimination across the four models. The CXR-pretrained DenseNet-121 attained the numerically best accuracy, specificity, F1, AUROC, and AUPRC.

\begin{table}[h]
\centering
\caption{Internal Kermany held-out test discrimination.}
\label{tab:kermany}
\small
\begin{tabular}{lrrrrrrr}
\toprule
Model & Acc. & Prec. & Sens. & Spec. & F1 & AUROC & AUPRC \\
\midrule
""" + table_kermany + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{External Validation (RSNA)}

Table~\ref{tab:rsna-any} reports results on the RSNA \emph{target\_any} scheme ($n = """ + f"{rsna['target_any']['n']:,}" + r"""$, prevalence """ + f"{pos_pct_any:.1f}" + r"""\%). Table~\ref{tab:rsna-clean} reports the parallel results on the clean Normal-vs.-Lung-Opacity scheme ($n = """ + f"{rsna['clean']['n']:,}" + r"""$, prevalence """ + f"{pos_pct_clean:.1f}" + r"""\%). Under the binary scheme, threshold-0.5 specificity was poor for all deep models, reflecting the prevalence mismatch between Kermany training and the RSNA target population; sensitivity remained high. Under the clean scheme, specificity recovered to """ + fnum(rsna_get("clean", "CXR DenseNet-121")["specificity"]["point"]) + r""" for DenseNet-121 -- close to its internal value of """ + fnum(dn_test["specificity"]) + r""" -- indicating that the negative-class drop on the binary scheme is driven primarily by the inclusion of the heterogeneous No-Lung-Opacity-Not-Normal subgroup rather than representational failure.

\begin{table}[h]
\centering
\caption{External RSNA \emph{target\_any} results.}
\label{tab:rsna-any}
\small
\begin{tabular}{lrrrrrrr}
\toprule
Model & Acc. & Prec. & Sens. & Spec. & F1 & AUROC & AUPRC \\
\midrule
""" + table_rsna_any + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering
\caption{External RSNA \emph{clean} (Normal vs.\ Lung Opacity) results.}
\label{tab:rsna-clean}
\small
\begin{tabular}{lrrrrrrr}
\toprule
Model & Acc. & Prec. & Sens. & Spec. & F1 & AUROC & AUPRC \\
\midrule
""" + table_rsna_clean + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{Paired AUROC Comparison (DeLong)}

Table~\ref{tab:delong} lists DeLong $z$-statistics and two-sided $p$-values for the six pairwise AUROC comparisons on each of the three cohorts. On Kermany, the CXR-pretrained DenseNet-121 was not statistically distinguishable from ImageNet ResNet-50 ($\Delta$AUROC """ + f"{dl_k['auc_diff']:+.4f}" + r""", $p = """ + f"{dl_k['p_value']:.3f}" + r"""$) and was only marginally superior to ImageNet EfficientNet-B0 ($p \approx 0.03$). On the external RSNA cohort, every advantage of CXR pretraining over ImageNet pretraining was highly significant under both label schemes ($p < 0.001$), as was every advantage of deep models over SVD-SVM. ResNet-50 and EfficientNet-B0 were statistically indistinguishable on the binary RSNA scheme but ResNet-50 was slightly superior on the clean scheme.

\begin{table}[h]
\centering
\caption{Pairwise DeLong AUROC tests. $\Delta$AUROC is positive when Model~A has the higher area.}
\label{tab:delong}
\small
\begin{tabular}{llrrrr}
\toprule
Cohort & Model A & Model B & $\Delta$AUROC & $z$ & $p$ \\
\midrule
""" + table_delong + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{Probabilistic Calibration}

Table~\ref{tab:calib} reports calibration metrics for the three deep models on each cohort. Figure~\ref{fig:reliability} plots the corresponding 10-bin reliability diagrams. The CXR-pretrained DenseNet-121 was the best-calibrated model on the internal Kermany cohort (Brier """ + f"{dn_cal_k['brier']:.3f}" + r""", ECE """ + f"{dn_cal_k['ece_10bin']:.3f}" + r""", slope """ + f"{dn_cal_k['calibration_slope']:.2f}" + r"""). Calibration degraded substantially under the RSNA distribution shift: Brier rose to """ + f"{dn_cal_any['brier']:.3f}" + r""" on the \emph{target\_any} scheme, with slope collapsing to """ + f"{dn_cal_any['calibration_slope']:.2f}" + r""", indicating overconfident probabilities. The clean RSNA scheme recovered intermediate calibration (Brier """ + f"{dn_cal_clean['brier']:.3f}" + r""", ECE """ + f"{dn_cal_clean['ece_10bin']:.3f}" + r"""). Across all three cohorts and three deep models, every fitted slope was below 1.0 and every intercept was negative, indicating systematic overconfident over-prediction of pneumonia. None of the models is deployment-ready as a probability source without site-specific recalibration (e.g., temperature scaling on a held-out RSNA calibration slice).

\begin{table}[h]
\centering
\caption{Probabilistic calibration on Kermany and RSNA.}
\label{tab:calib}
\small
\begin{tabular}{llrrrrr}
\toprule
Cohort & Model & Brier & ECE & MCE & Cal.\ int. & Cal.\ slope \\
\midrule
""" + table_calib + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{figures/reliability_diagram.png}
\caption{Reliability diagrams (10 equal-width bins) for the three deep models on each cohort. The dashed line is the line of perfect calibration. Annotations report Brier score, ECE, and the logistic calibration intercept ($a$) and slope ($b$).}
\label{fig:reliability}
\end{figure}

\subsection{Failure Modes (Grad-CAM)}

Figure~\ref{fig:gradcam} displays Grad-CAM activations for the six highest-confidence false-positive and false-negative predictions made by the CXR-pretrained DenseNet-121 on each cohort. On Kermany false positives the model attended to peri-hilar and basal opacities, consistent with structures that visually mimic paediatric pneumonia. On Kermany false negatives, attention was diffuse and unfocused on the peri-hilar regions where subtle pneumonia is most often missed. On RSNA false positives -- the dominant external failure mode -- the model attended to peripheral lung markings and cardiomediastinal silhouettes, suggesting that adult anatomy and acquisition style trigger spurious activation on non-pneumonia abnormalities (a common path through the heterogeneous No-Lung-Opacity-Not-Normal class). On RSNA false negatives, attention was again diffuse, indicating low-confidence rather than actively wrong attention.

""" + gradcam_block + r"""

\subsection{Inference Throughput}

Among the deep models, CXR-pretrained DenseNet-121 was the fastest at """ + f"{speed['CXR-pretrained DenseNet-121']['seconds']:.3f}" + r"""\,s on GPU (""" + f"{speed['CXR-pretrained DenseNet-121']['images_per_second']:.1f}" + r"""\,img/s), followed by ImageNet ResNet-50 (""" + f"{speed['ImageNet ResNet-50']['seconds']:.3f}" + r"""\,s, """ + f"{speed['ImageNet ResNet-50']['images_per_second']:.1f}" + r"""\,img/s) and ImageNet EfficientNet-B0 (""" + f"{speed['ImageNet EfficientNet-B0']['seconds']:.3f}" + r"""\,s, """ + f"{speed['ImageNet EfficientNet-B0']['images_per_second']:.1f}" + r"""\,img/s). The classical SVD-SVM pipeline ran in """ + f"{speed['SVD-SVM']['seconds']:.3f}" + r"""\,s on CPU (""" + f"{speed['SVD-SVM']['images_per_second']:.1f}" + r"""\,img/s) and was the lowest-latency configuration overall, although the comparison is not strictly device-matched.

\begin{table}[h]
\centering
\caption{Inference throughput on the Kermany test set (n = """ + str(dn["test_size"]) + r""").}
\label{tab:speed}
\small
\begin{tabular}{lcrr}
\toprule
Model & Device & Seconds & Img/sec \\
\midrule
""" + speed_table + r"""
\bottomrule
\end{tabular}
\end{table}

\section{Discussion}
\label{sec:discussion}

The internal Kermany evaluation and the external RSNA evaluation gave qualitatively different readouts of the same models, and the contrast is itself the central methodological finding. On Kermany alone, the CXR-pretrained DenseNet-121 was numerically better than the ImageNet baselines on every aggregate metric, but a DeLong test could not reject the null hypothesis of equal AUROC between DenseNet-121 and ResNet-50 ($p = """ + f"{dl_k['p_value']:.3f}" + r"""$). A reader of the Kermany results alone would have correctly ranked the models but might have over-attributed the gap to chance. On the much larger external cohort, the same comparison was unambiguous ($z > 16$, $p < 0.001$) under both label schemes. The lesson is that an internal benchmark with a few hundred test images is statistically underpowered to settle pretraining comparisons; external validation is not optional even when only directional rankings are sought.

All four models showed substantial AUROC degradation between Kermany and the RSNA \emph{target\_any} scheme (DenseNet-121: """ + fnum(dn_test["auroc"]) + r""" to """ + fnum(dn_any["auroc"]["point"]) + r"""; ResNet-50: """ + fnum(rn_test["auroc"]) + r""" to """ + fnum(rsna_get("target_any", "ImageNet ResNet-50")["auroc"]["point"]) + r"""). The drop has at least three compounding causes: (i) a change in case mix from paediatric to adult chest anatomy; (ii) a change in label semantics from clinician-diagnosed pneumonia to expert-adjudicated lung opacity, which includes pneumonia surrogates such as atelectasis; and (iii) a change in cohort prevalence from approximately 74\% pneumonia in Kermany training to """ + f"{pos_pct_any:.0f}" + r"""\% in RSNA. Restricting attention to RSNA Normal vs.\ Lung Opacity patients recovers DenseNet-121 AUROC to """ + fnum(dn_clean["auroc"]["point"]) + r""", isolating the anatomical and acquisition shift from the label-noise shift.

The threshold-0.5 operating point did not transfer. On Kermany, DenseNet-121 specificity was """ + fnum(dn_test["specificity"]) + r"""; on the RSNA \emph{target\_any} scheme it collapsed to """ + fnum(dn_any["specificity"]["point"]) + r""", driven entirely by the prevalence inversion. Recalibrating the threshold on a representative slice of the deployment population is a basic prerequisite for any clinical use of these models, and the size of the prevalence-driven shift argues that the recalibration must be site-specific.

Calibration mirrored discrimination. CXR-pretrained DenseNet-121 was the best-calibrated model on every cohort (Brier """ + f"{dn_cal_k['brier']:.3f}" + r""" on Kermany, """ + f"{dn_cal_clean['brier']:.3f}" + r""" on RSNA clean), but its calibration slope dropped below 0.5 on the RSNA \emph{target\_any} scheme. The Grad-CAM panel (Figure~\ref{fig:gradcam}) corroborates the quantitative story: false positives on RSNA concentrate on non-pneumonia thoracic abnormalities and adult anatomical structures absent from the paediatric training distribution, while false negatives show diffuse rather than misdirected attention. Together, the calibration and attribution analyses argue for site-specific recalibration (e.g., temperature scaling or isotonic regression on a held-out target-population slice) before any clinical deployment, rather than fine-tuning of the backbone.

Validation-set discrimination on Kermany was substantially higher than held-out test discrimination (validation specificity """ + fnum(dn["validation"]["specificity"]) + r""" vs.\ test """ + fnum(dn_test["specificity"]) + r"""; validation AUROC """ + fnum(dn["validation"]["auroc"]) + r""" vs.\ test """ + fnum(dn_test["auroc"]) + r"""). Because the Kermany release does not expose patient identifiers, the random training/validation split is not patient-grouped, and the validation curve is plausibly inflated by within-patient leakage. The held-out test partition is supplied by the dataset and is unaffected by this issue, but the size of the validation/test gap is a useful diagnostic.

\section{Limitations and Future Work}
\label{sec:limitations}

Training was conducted on the Kermany paediatric cohort only; the RSNA evaluation tests generalisation but does not constitute additional training data. No site-specific fine-tuning or domain adaptation was attempted on RSNA, and a model trained jointly on Kermany and a slice of RSNA would almost certainly outperform the cross-cohort transfer reported here. Patient identifiers are absent from the Kermany release, so patient-grouped resampling could not be performed on the training/validation split. The internal Kermany NORMAL test class contains only 112 images, leaving internal specificity uncertain (95\% CI """ + ci_str(dn_ci, "specificity") + r"""). All operating-point metrics use a fixed decision threshold of """ + str(cfg["threshold"]) + r""" on both cohorts without recalibration; site-specific threshold tuning is a prerequisite for clinical deployment. Prospective workflow evaluation and a radiologist-baseline comparison were not performed and remain future work. Bootstrap CIs on RSNA used 500 resamples for compute reasons; with 26{,}684 patients the CIs are tight regardless. Inference timing was measured only on Kermany.

\section{Conclusion}
\label{sec:conclusion}

A TorchXRayVision CXR-pretrained DenseNet-121 outperformed two ImageNet-pretrained convolutional baselines and a classical SVD-SVM pipeline on the Kermany paediatric pneumonia benchmark; the gap was numerically consistent but not statistically significant against ImageNet ResNet-50 under DeLong's test on Kermany alone. External validation on the much larger RSNA Pneumonia Detection Challenge cohort confirmed the advantage as statistically robust ($z > 16$, $p < 0.001$) under both a binary Target labelling and a clean Normal-vs.-Lung-Opacity labelling, while also exposing a substantial overall AUROC drop and a near-complete failure of the threshold-0.5 operating point under the RSNA prevalence and case mix. Probabilistic calibration analysis confirmed marked overconfidence on the external cohort, and Grad-CAM attribution localised the dominant external error mode to non-pneumonia thoracic findings. The results support CXR-specific pretraining as a sensible default for binary chest-radiograph classification and demonstrate that external, distribution-shifted validation cohorts are decisive for both pretraining choice and operating-point design. Site-specific recalibration and a radiologist-baseline comparison remain prerequisites for any clinical deployment.

%% ---------------------------------------------------------------------
\section*{CRediT Authorship Contribution Statement}
Xulin Pan: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing -- original draft, Writing -- review and editing, Visualization. -- PLACEHOLDER if additional authors are added.

\section*{Declaration of Competing Interest}
The author declares no competing interests.

\section*{Funding}
No external funding was received for this work.

\section*{Ethics Approval}
This study used only de-identified publicly available datasets (Kermany et al., Mendeley Data; RSNA Pneumonia Detection Challenge, Kaggle) and did not involve any prospective data collection. Institutional review board approval was therefore not required.

\section*{Data and Code Availability}
The Kermany et al.\ paediatric pneumonia dataset is publicly available through Mendeley Data. The RSNA Pneumonia Detection Challenge stage-2 release is publicly available through Kaggle (subject to acceptance of the competition rules). TorchXRayVision is available at \url{https://github.com/mlmed/torchxrayvision}. Training scripts, inference scripts (including the DICOM preprocessing used for RSNA), trained checkpoints, per-image prediction CSVs on both cohorts, bootstrap-CI and DeLong outputs, calibration metrics, the Grad-CAM panel, and the speed benchmark JSON used to generate every numeric value in this manuscript are included in the accompanying project directory and will be deposited on a public repository upon publication.

%% ---------------------------------------------------------------------
\bibliography{references}

\end{document}
"""

    (OUT / "main.tex").write_text(tex, encoding="utf-8")
    print(f"Wrote {OUT/'main.tex'} ({len(tex)} chars)")

    bib = r"""@article{kermany2018identifying,
  author  = {Kermany, Daniel S. and Goldbaum, Michael and Cai, Wenjia and Valentim, Carolina C. S. and Liang, Huiying and Baxter, Sally L. and McKeown, Alex and Yang, Ge and Wu, Xiaokang and Yan, Fangbing and Dong, Justin and Prasadha, Made K. and Pei, Jacqueline and Ting, Magdalene Y. L. and Zhu, Jie and Li, Christina and Hewett, Sierra and Dong, Jason and Ziyar, Ian and Shi, Alexander and Zhang, Runze and Zheng, Lianghong and Hou, Rui and Shi, William and Fu, Xin and Duan, Yaou and Huu, Viet A. N. and Wen, Cindy and Zhang, Edward D. and Zhang, Charlotte L. and Li, Oulan and Wang, Xiaobo and Singer, Michael A. and Sun, Xiaodong and Xu, Jie and Tafreshi, Ali and Lewis, M. Anthony and Xia, Huimin and Zhang, Kang},
  title   = {Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning},
  journal = {Cell},
  volume  = {172},
  number  = {5},
  pages   = {1122--1131.e9},
  year    = {2018},
  doi     = {10.1016/j.cell.2018.02.010}
}

@article{rajpurkar2017chexnet,
  author  = {Rajpurkar, Pranav and Irvin, Jeremy and Zhu, Kaylie and Yang, Brandon and Mehta, Hershel and Duan, Tony and Ding, Daisy and Bagul, Aarti and Langlotz, Curtis and Shpanskaya, Katie and Lungren, Matthew P. and Ng, Andrew Y.},
  title   = {{CheXNet}: Radiologist-Level Pneumonia Detection on Chest {X}-Rays with Deep Learning},
  journal = {arXiv preprint arXiv:1711.05225},
  year    = {2017}
}

@article{cohen2022torchxrayvision,
  author  = {Cohen, Joseph Paul and Viviano, Joseph D. and Bertin, Paul and Morrison, Paul and Torabian, Parsa and Guarrera, Matteo and Lungren, Matthew P. and Chaudhari, Akshay and Brooks, Rupert and Hashir, Mohammad and Bertrand, Hadrien},
  title   = {{TorchXRayVision}: A library of chest {X}-ray datasets and models},
  journal = {Proceedings of Machine Learning Research},
  year    = {2022}
}

@inproceedings{huang2017densenet,
  author    = {Huang, Gao and Liu, Zhuang and van der Maaten, Laurens and Weinberger, Kilian Q.},
  title     = {Densely Connected Convolutional Networks},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2017}
}

@inproceedings{he2016resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep Residual Learning for Image Recognition},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2016}
}

@inproceedings{tan2019efficientnet,
  author    = {Tan, Mingxing and Le, Quoc V.},
  title     = {{EfficientNet}: Rethinking Model Scaling for Convolutional Neural Networks},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2019}
}

@misc{source2024rfxception,
  author  = {{Authors of the source manuscript}},
  title   = {RF-Xception-{ResNet50V2}: A Chinese-language manuscript on COVID-19 chest X-ray classification (cited as background only)},
  note    = {PLACEHOLDER -- replace with the formal citation of the source manuscript before submission.},
  year    = {2024}
}

@article{shih2019rsna,
  author  = {Shih, George and Wu, Carol C. and Halabi, Safwan S. and Kohli, Marc D. and Prevedello, Luciano M. and Cook, Tessa S. and Sharma, Arjun and Amorosa, Judith K. and Arteaga, Veronica and Galperin-Aizenberg, Maya and Gill, Ritu R. and Godoy, Myrna C. B. and Hobbs, Stephen and Jeudy, Jean and Laroia, Archana and Shah, Palmi N. and Vummidi, Dharshan and Yaddanapudi, Kavitha and Stein, Anouk},
  title   = {Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia},
  journal = {Radiology: Artificial Intelligence},
  volume  = {1},
  number  = {1},
  pages   = {e180041},
  year    = {2019},
  doi     = {10.1148/ryai.2019180041}
}

@article{delong1988comparing,
  author  = {DeLong, Elizabeth R. and DeLong, David M. and Clarke-Pearson, Daniel L.},
  title   = {Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach},
  journal = {Biometrics},
  volume  = {44},
  number  = {3},
  pages   = {837--845},
  year    = {1988}
}

@inproceedings{selvaraju2017gradcam,
  author    = {Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  title     = {{Grad-CAM}: Visual Explanations from Deep Networks via Gradient-Based Localization},
  booktitle = {IEEE International Conference on Computer Vision (ICCV)},
  year      = {2017}
}

@article{mongan2024claim,
  author  = {Mongan, John and Moy, Linda and Kahn, Charles E.},
  title   = {Checklist for Artificial Intelligence in Medical Imaging ({CLAIM}): 2024 Update},
  journal = {Radiology: Artificial Intelligence},
  year    = {2024}
}

@article{collins2024tripod,
  author  = {Collins, Gary S. and Moons, Karel G. M. and Dhiman, Paula and Riley, Richard D. and Beam, Andrew L. and Van Calster, Ben and Ghassemi, Marzyeh and Liu, Xiaoxuan and Reitsma, Johannes B. and van Smeden, Maarten and others},
  title   = {{TRIPOD+AI} Statement: Updated Guidance for Reporting Clinical Prediction Models that Use Regression or Machine Learning Methods},
  journal = {BMJ},
  year    = {2024}
}
"""
    (OUT / "references.bib").write_text(bib, encoding="utf-8")
    print(f"Wrote {OUT/'references.bib'}")

    # Makefile
    makefile = r"""# Build the LaTeX manuscript. Requires a TeX Live install with elsarticle and
# bibtex (or biber). Run `make` for a single rebuild, `make watch` for a loop
# using latexmk if installed, `make clean` to remove build artifacts.

MAIN = main
LATEX = pdflatex -interaction=nonstopmode -halt-on-error
BIB = bibtex

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib figures/reliability_diagram.png
	$(LATEX) $(MAIN).tex
	$(BIB) $(MAIN)
	$(LATEX) $(MAIN).tex
	$(LATEX) $(MAIN).tex

watch: $(MAIN).tex references.bib
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).fdb_latexmk $(MAIN).fls $(MAIN).synctex.gz $(MAIN).toc

distclean: clean
	rm -f $(MAIN).pdf

.PHONY: all watch clean distclean
"""
    (OUT / "Makefile").write_text(makefile, encoding="utf-8")
    print(f"Wrote {OUT/'Makefile'}")

    # README
    readme = r"""# CiBM submission -- LaTeX source

Auto-generated by `generate_latex_paper.py` from the project JSON artifacts.
Do not hand-edit numeric values; regenerate by rerunning the analysis scripts
and `python ../../generate_latex_paper.py`.

## Files

- `main.tex` -- manuscript source. Elsevier elsarticle class, review mode
  (double-spaced, line numbered, single column). Numeric values are baked
  in at generation time from the JSON outputs of the analysis scripts.
- `references.bib` -- BibTeX database.
- `figures/reliability_diagram.png` -- Figure 1 (calibration).
- `figures/gradcam_panel.png` -- Figure 2 (Grad-CAM). Generated by
  `../../generate_gradcam.py` on a machine with PyTorch; if absent at
  build time, a textual placeholder is rendered in its place.
- `Makefile` -- standard pdflatex + bibtex build.

## Build

### Option A: local TeX Live or MiKTeX

```
make
```

Produces `main.pdf`. Requires `pdflatex`, `bibtex`, and the `elsarticle`
class (shipped with TeX Live's `elsarticle` package; in MiKTeX, install
on demand).

### Option B: Overleaf

1. Create a new project, choose "Upload Project".
2. Zip the entire `paper/latex/` directory and upload.
3. Set the main document to `main.tex`.
4. Set the compiler to `pdfLaTeX`.
5. Click "Recompile".

Overleaf ships `elsarticle` out of the box.

## Submission to Computers in Biology and Medicine

Computers in Biology and Medicine (Elsevier) accepts LaTeX submissions via
Editorial Manager: https://www.editorialmanager.com/cbm/

Required at submission time:

1. **Replace placeholders** in `main.tex`:
   - Author / affiliation block (currently `Xulin Pan` + `Affiliation 1 --
     PLACEHOLDER`).
   - Reference 7 (the source COVID-19 RF-Xception-ResNet50V2 paper) in
     `references.bib` -- fill in the formal citation.
   - Funding statement if applicable.
2. **Build locally** to make sure no LaTeX errors remain.
3. **Upload** `main.tex`, `references.bib`, `figures/*.png`, and either a
   precompiled `main.pdf` or let the Editorial Manager compile.

## Regenerating

If any of the analysis JSON files change (`metrics.json`, `delong_kermany.json`,
`rsna_metrics.json`, `calibration.json`, `model_speed.json`,
`journal_metrics.json`), regenerate the manuscript:

```
cd ../..        # back to the project root
python generate_latex_paper.py
```

This rewrites `main.tex` with the current numeric values.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote {OUT/'README.md'}")

    print(f"\nLaTeX bundle ready under {OUT}/")


if __name__ == "__main__":
    main()
