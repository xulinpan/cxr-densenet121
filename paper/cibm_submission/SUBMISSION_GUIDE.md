# Computers in Biology and Medicine -- Submission Guide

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
