"""
Streamlit app — Pneumonia CXR: enhance, classify, detect, segment, report.

Run from the project root:
    streamlit run app/streamlit_app.py

Works out-of-the-box in DEMO mode (pretrained-only weights). Drop trained
weights into weights/ to switch heads to clinical mode automatically.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

# make project root importable when launched via `streamlit run app/...`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_image, to_rgb                     # noqa: E402
from src.utils import viz                                       # noqa: E402
from src.models import enhancement as enh                       # noqa: E402
from src.report.report_generator import report_from_results     # noqa: E402

st.set_page_config(page_title="Pneumonia CXR AI", page_icon="🫁", layout="wide")


# --------------------------------------------------------------------------- #
# Model loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models…")
def get_predictor():
    from src.inference.predict import CXRPredictor
    return CXRPredictor()


def load_uploaded(file) -> np.ndarray:
    suffix = Path(file.name).suffix.lower()
    tmp = ROOT / "outputs" / f"_upload{suffix}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(file.getbuffer())
    return to_rgb(read_image(tmp))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🫁 Pneumonia CXR AI")
st.sidebar.caption("Classification · Detection · Segmentation · "
                   "Enhancement · Report")

uploaded = st.sidebar.file_uploader(
    "Upload a chest X-ray (DICOM / PNG / JPG)",
    type=["dcm", "dicom", "png", "jpg", "jpeg"],
)
patient_id = st.sidebar.text_input("Patient ID", value="ANON")
view = st.sidebar.selectbox("View", ["PA", "AP", "Lateral"], index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("Enhancement")
do_denoise = st.sidebar.checkbox("Denoise", value=True)
do_clahe = st.sidebar.checkbox("CLAHE contrast", value=True)
do_sharpen = st.sidebar.checkbox("Sharpen", value=True)
use_enhanced_for_ai = st.sidebar.checkbox("Run AI on enhanced image", value=False,
                                          help="Off = models see the original image "
                                               "(recommended; models trained on raw).")

st.sidebar.markdown("---")
st.sidebar.warning("Research/education tool. **Not a medical device.** "
                   "All outputs require radiologist review.")

st.title("Chest X-Ray Pneumonia Pipeline")

if uploaded is None:
    st.info("⬅️ Upload a chest X-ray to begin. "
            "The app runs in **demo mode** until trained weights are placed in "
            "`weights/`.")
    st.stop()

rgb = load_uploaded(uploaded)
enhanced = enh.enhance_pipeline(rgb, do_denoise=do_denoise,
                                do_clahe=do_clahe, do_sharpen=do_sharpen)
enhanced_rgb = to_rgb(enhanced)
q = enh.quality_report(rgb, enhanced_rgb)
ai_input = enhanced_rgb if use_enhanced_for_ai else rgb

predictor = get_predictor()

tabs = st.tabs(["🔧 Enhancement", "🩺 Classification", "🎯 Detection",
                "🫁 Segmentation", "📝 Report"])

# --------------------------------------------------------------------------- #
# Tab 1 — Enhancement
# --------------------------------------------------------------------------- #
with tabs[0]:
    st.subheader("Image quality improvement")
    c1, c2 = st.columns(2)
    c1.image(rgb, caption="Original", use_container_width=True)
    c2.image(enhanced_rgb, caption="Enhanced", use_container_width=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sharpness", f"{q['sharpness_after']:.0f}",
              f"{q['sharpness_gain_pct']:+.0f}%")
    m2.metric("Contrast", f"{q['contrast_after']:.1f}",
              f"{q['contrast_gain_pct']:+.0f}%")
    m3.metric("Denoise", "on" if do_denoise else "off")
    m4.metric("CLAHE", "on" if do_clahe else "off")

# --------------------------------------------------------------------------- #
# Tab 2 — Classification
# --------------------------------------------------------------------------- #
with tabs[1]:
    st.subheader("Pneumonia classification")
    clf = predictor.classify(ai_input, with_cam=True)
    if clf.demo:
        st.warning("Classifier in **DEMO mode** (untrained head) — result illustrative.")
    color = "🔴" if clf.label == "Pneumonia" else "🟢"
    st.markdown(f"### {color} {clf.label}")
    st.progress(min(max(clf.prob_pneumonia, 0.0), 1.0),
                text=f"P(Pneumonia) = {clf.prob_pneumonia:.1%}")
    st.bar_chart(clf.probs)
    if clf.cam is not None:
        st.image(viz.blend_heatmap(ai_input, clf.cam),
                 caption="Grad-CAM — regions driving the prediction",
                 use_container_width=True)
    else:
        st.caption("Grad-CAM shown once a trained classifier is loaded.")

# --------------------------------------------------------------------------- #
# Tab 3 — Detection
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.subheader("Opacity detection")
    det = predictor.detect(ai_input)
    if det.demo:
        st.warning("Detector using **COCO-pretrained** weights (demo). Boxes are "
                   "illustrative until trained on RSNA.")
    if det.boxes:
        st.image(viz.draw_boxes(ai_input, det.boxes, det.scores),
                 caption=f"{len(det.boxes)} region(s) detected",
                 use_container_width=True)
        st.write({f"box_{i+1}": {"score": round(s, 3),
                                 "xyxy": [round(v) for v in b]}
                  for i, (b, s) in enumerate(zip(det.boxes, det.scores))})
    else:
        st.success("No opacities above threshold.")

# --------------------------------------------------------------------------- #
# Tab 4 — Segmentation
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.subheader("Lung segmentation")
    seg = predictor.segment(ai_input)
    if seg.demo:
        st.warning("Segmenter in **DEMO mode** (untrained decoder) — mask illustrative.")
    st.image(viz.overlay_mask(ai_input, seg.mask),
             caption=f"Lung mask overlay — aerated area ≈ {seg.lung_area_frac*100:.0f}%",
             use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 5 — Report
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.subheader("Structured radiology report (draft)")
    h, w = ai_input.shape[:2]
    report = report_from_results(clf, det, seg, image_width=w, image_height=h,
                                 quality_metrics=q, patient_id=patient_id, view=view)
    st.code(report["text"], language="text")
    st.download_button("⬇️ Download report (.txt)",
                       data=report["text"].encode("utf-8"),
                       file_name=f"cxr_report_{patient_id}.txt",
                       mime="text/plain")
