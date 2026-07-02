# Case Study — AI-Assisted Pneumonia Workup in the Radiology & Pathology Department

*Medical Elective — AI in Healthcare (Textbook-Cookbook companion project)*

## 1. Clinical scenario

A district teaching hospital runs a busy chest-radiograph service. On a typical
day the Radiology & Pathology department receives several hundred frontal chest
X-rays (CXRs), many ordered to rule in or out **community-acquired pneumonia**.
Two pressures collide: (1) reporting turnaround must stay short for febrile,
breathless patients in the emergency department, and (2) a limited number of
radiologists cannot pre-read every film immediately, so subtle early
consolidations are occasionally reported late.

The department is asked to pilot an AI decision-support pipeline that performs,
on each incoming CXR, five concrete tasks and produces a draft report a
radiologist can verify and sign:

1. **Image quality improvement** — normalise and enhance films of variable
   exposure and noise so downstream reading (human and machine) is easier.
2. **Classification** — flag each film as *Normal* vs *Pneumonia* with a
   calibrated probability, and triage the worklist accordingly.
3. **Detection** — localise the airspace opacity with a bounding box so the
   reader's eye goes straight to it.
4. **Segmentation** — delineate the lung fields to bound where findings can
   legitimately occur and to quantify aerated lung.
5. **Report drafting** — assemble the above into a structured, auditable draft
   report (Findings / Impression / Recommendation).

This maps directly onto the textbook's framing of *classification vs detection
vs segmentation* (Ch. 10) and the *clinical explanation report template*
(Ch. 11), and is implemented in the accompanying `pneumonia_cxr_pipeline/`.

## 2. Why three different vision tasks, not one

The three recognition tasks answer three different clinical questions and are
deliberately kept separate:

- **Classification** answers *"is there pneumonia?"* — a whole-image decision
  ideal for worklist triage. Cheapest to train, easiest to calibrate, but says
  nothing about *where*.
- **Detection** answers *"where is the opacity?"* — a box that directs
  attention and supports follow-up comparison. Needs annotated boxes (RSNA
  provides them).
- **Segmentation** answers *"which pixels are lung?"* — used here to bound
  findings, exclude out-of-lung artefacts, and quantify the aerated fraction
  (a crude severity/technical-adequacy signal).

Running all three and cross-checking them (e.g. a positive classification with
no detected box, or a box outside the segmented lung) is itself a useful
quality gate.

## 3. Pipeline design

```
      DICOM/PNG CXR
            │
   ┌────────▼─────────┐
   │ Image quality    │  CLAHE + NL-means denoise + unsharp
   │ improvement      │  (classical, deterministic, CPU, no training)
   └────────┬─────────┘
            │ (models read the ORIGINAL by default; enhanced view for humans)
   ┌────────▼───────────────────────────────────────────┐
   │  Classification   Detection        Segmentation     │
   │  DenseNet121      Faster R-CNN     U-Net (ResNet34)  │
   │  → P(pneumonia)   → opacity boxes  → lung mask       │
   │  + Grad-CAM                                          │
   └────────┬───────────────────────────────────────────┘
            │
   ┌────────▼─────────┐
   │ Report drafting  │  deterministic template → Findings/Impression/Rec.
   └────────┬─────────┘
            │
      Radiologist review & sign  ← human in the loop (mandatory)
```

**Design choices worth noting**

- *Transfer learning throughout.* ImageNet-pretrained DenseNet121/ResNet and a
  COCO-pretrained detector give strong features from a modest, imbalanced
  medical dataset. This is the standard, data-efficient recipe for CXR.
- *Enhancement is classical, not learned.* CLAHE/denoise/unsharp are
  deterministic, instant, and trusted by radiologists; there is no risk of a
  generative model hallucinating structures into the image. By default the AI
  models still see the **original** pixels (they are trained on raw data);
  enhancement is primarily for the human reader and is an optional AI input.
- *Demo mode.* Any head without trained weights falls back to
  pretrained-only weights and is explicitly labelled "DEMO / not clinically
  valid" in both the UI and the report — so the system is demonstrable on day
  one without ever masquerading as validated.

## 4. Data

- **RSNA Pneumonia Detection Challenge** — CXRs with lung-opacity bounding
  boxes and a Normal/Not-Normal/Lung-Opacity label. Used for classification
  (patient-level positive/negative) and detection (boxes).
- **Lung-mask dataset** (Montgomery / Shenzhen / JSRT) — for training the
  segmenter, since RSNA has no lung masks.

Key data hazards addressed (textbook Recipe 3, *Detect Data Leakage*):

- **Patient-level splitting** — a patient's images must not appear in both
  train and validation (avoids optimistic leakage). Classification aggregates
  to one label per `patientId` before splitting.
- **Class imbalance** — RSNA is roughly 3:1 normal:pneumonia; the classifier
  uses inverse-frequency class weights in the loss.
- **Acquisition confounders** — models can cheat on scanner/portable-marker
  artefacts. Mitigations: enhancement normalisation, and reporting performance
  by subgroup (see §6).

## 5. Metrics (per textbook Appendix A / Ch. 3)

| Task | Primary metric | Secondary |
|------|----------------|-----------|
| Classification | ROC-AUC | Sensitivity, specificity, PPV/NPV at chosen threshold; calibration curve |
| Detection | mAP @ IoU 0.5 (RSNA metric) | Precision–recall per confidence |
| Segmentation | Dice coefficient | IoU; loss = BCE + Dice |
| Enhancement | No-reference sharpness (variance of Laplacian) | RMS contrast; before/after delta |

Threshold selection is a clinical decision: for a *triage/rule-out* use we bias
toward **high sensitivity** (catch pneumonias, tolerate more false positives),
then let the radiologist adjudicate.

## 6. Safety, fairness & governance

- **Human-in-the-loop is mandatory.** Every report is a *draft* carrying an
  explicit "not a final diagnosis — must be verified and signed" disclaimer.
- **Explainability.** Grad-CAM shows what drove the classification; the reader
  can sanity-check that the model attends to the opacity, not to a corner label.
- **Subgroup evaluation.** Report AUC/sensitivity by age band, sex, and view
  (PA/AP/portable) to surface performance gaps before deployment
  (textbook §5.8 model-reporting guidelines).
- **Calibration.** Probabilities are only useful for triage if calibrated;
  monitor with a reliability diagram and recalibrate (e.g. temperature scaling)
  if drift appears.
- **Distribution shift monitoring.** After go-live, track input statistics and
  positive-rate over time; a sudden shift (new scanner, new protocol) triggers
  re-validation.
- **Scope limits stated in the report.** The model assesses *pneumonia/airspace
  opacity only*; effusion, pneumothorax, masses, and lines/tubes are **not**
  assessed and the report says so explicitly, so absence of a flag is never read
  as "all clear".

## 7. Deployment

The pipeline is packaged as a **Streamlit** app (`app/streamlit_app.py`) with
five tabs mirroring the five tasks, plus a CLI (`predict_cli.py`) for batch or
integration use. Suggested clinical integration:

1. Modality/PACS pushes the CXR (DICOM) to the service.
2. Pipeline runs enhancement → 3 models → report draft.
3. Positive/high-probability studies are **re-prioritised on the worklist**.
4. Radiologist opens the study with the draft report and Grad-CAM pre-loaded,
   edits, and signs. The signed report — not the AI draft — is the record.

## 8. Limitations

- Pneumonia on CXR is a radiographic pattern, not a microbiological diagnosis;
  final diagnosis integrates clinical, laboratory (pathology), and sometimes CT
  data — hence the *Radiology **and Pathology*** framing.
- Demo-mode outputs are illustrative only. Clinical claims require training on
  the full dataset **and** a prospective validation on the local population.
- Bounding boxes and lung masks are decision *support*; they do not replace
  systematic image review.

## 9. How this maps to the deliverable code

| Case-study element | Where it lives |
|--------------------|----------------|
| Image quality improvement | `src/models/enhancement.py` |
| Classification (+Grad-CAM) | `src/models/classifier.py`, `src/inference/gradcam.py` |
| Detection | `src/models/detector.py` |
| Segmentation | `src/models/segmenter.py` |
| Report drafting | `src/report/report_generator.py` |
| Unified inference | `src/inference/predict.py` |
| Training | `src/train/train_*.py` |
| Deployment | `app/streamlit_app.py`, `predict_cli.py` |
