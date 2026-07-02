# Pneumonia CXR — Detection, Segmentation & Diagnosis Pipeline

An end-to-end chest-radiograph (CXR) pipeline for the Radiology & Pathology
department case study: **image-quality improvement → classification →
opacity detection → lung segmentation → automated report drafting**, deployed as
a Streamlit app.

Built with transfer learning (ImageNet/COCO-pretrained backbones) so it is
**runnable before you train anything** (demo mode), and switches to clinical
mode automatically once trained weights are dropped into `weights/`.

> ⚠️ Research and education only. **Not a medical device.** Every output is an
> AI *draft* that must be reviewed and signed by a qualified radiologist.

---

## What it does (the five departmental tasks)

| Task | Method | Output |
|------|--------|--------|
| Image quality improvement | CLAHE + Non-Local-Means denoise + unsharp mask (classical, CPU) | Enhanced image + before/after sharpness & contrast metrics |
| Classification | DenseNet121 (ImageNet) fine-tuned, Normal vs Pneumonia | Label, P(pneumonia), Grad-CAM heatmap |
| Detection | Faster R-CNN (ResNet50-FPN) on RSNA boxes | Bounding boxes + confidence for lung opacities |
| Segmentation | U-Net (ResNet34 encoder) | Lung mask overlay + aerated-area fraction |
| Report drafting | Deterministic template (offline) | Structured EXAM/TECHNIQUE/FINDINGS/IMPRESSION report |

---

## Quick start

```bash
cd pneumonia_cxr_pipeline
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Launch the app (works immediately in demo mode)
streamlit run app/streamlit_app.py
```

Upload a CXR (DICOM/PNG/JPG) in the sidebar and walk through the five tabs.

CLI alternative:

```bash
python predict_cli.py path/to/cxr.dcm --patient-id P001 --save-report report.txt
```

---

## Getting the data (RSNA Pneumonia Detection Challenge)

```bash
# needs a Kaggle account + API token (~/.kaggle/kaggle.json)
kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/
unzip -q data/rsna-pneumonia-detection-challenge.zip -d data/
```

Expected layout (see `config.py` to change):

```
data/
  stage_2_train_images/         # DICOM
  stage_2_train_labels.csv      # patientId,x,y,width,height,Target
  stage_2_detailed_class_info.csv
  lung_seg/images/  lung_seg/masks/    # optional, for segmentation
```

For lung segmentation, use a mask dataset such as **Montgomery**, **Shenzhen**,
or **JSRT** (convert to `image.png` + `mask.png` pairs into `data/lung_seg/`).

---

## Training

```bash
python -m src.train.train_classifier --epochs 20 --batch-size 16
python -m src.train.train_detector   --epochs 15 --batch-size 4
python -m src.train.train_segmenter  --epochs 40 --batch-size 8
```

Each script saves the best checkpoint to `weights/`. The app and CLI pick these
up automatically and leave demo mode. Force CPU with `FORCE_CPU=1`.

---

## Project layout

```
pneumonia_cxr_pipeline/
├── config.py                 # all paths, backbones, thresholds
├── requirements.txt
├── predict_cli.py            # one-image CLI inference
├── app/streamlit_app.py      # 5-tab Streamlit UI
├── src/
│   ├── data/                 # RSNA + lung-mask datasets, transforms
│   ├── models/               # classifier, detector, segmenter, enhancement
│   ├── train/                # one training script per head
│   ├── inference/            # unified CXRPredictor + Grad-CAM
│   ├── report/               # template-based report generator
│   └── utils/                # DICOM I/O, visualization
├── weights/                  # drop trained .pt files here
└── docs/case_study.md        # the departmental case study write-up
```

---

## Metrics used (per the course textbook)

- **Classification**: ROC-AUC, sensitivity/specificity at the chosen threshold.
- **Detection**: mAP / IoU at 0.5 (RSNA challenge metric).
- **Segmentation**: Dice coefficient (training loss = BCE + Dice).
- **Quality**: no-reference sharpness (variance of Laplacian) and RMS contrast.

## Safety & governance
Demo/untrained heads are explicitly flagged in the UI and in the report text.
The report always carries a human-in-the-loop disclaimer. See `docs/case_study.md`
for the full validation, fairness, and deployment discussion.
