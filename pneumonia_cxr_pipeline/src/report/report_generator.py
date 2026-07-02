"""
Template-based radiology report generator (fully offline).

Turns the structured outputs of the classifier / detector / segmenter into
a standard-format chest-radiograph report:

    EXAM / TECHNIQUE / FINDINGS / IMPRESSION / RECOMMENDATION

The narrative is deterministic and rule-based (no LLM, no network), so it is
reproducible and auditable — appropriate for a decision-support draft that a
radiologist reviews and signs.

Follows the structure of the "Clinical explanation report template" (Ch. 11)
in the course textbook: state the finding, its location and extent, the model
confidence, and an explicit human-in-the-loop caveat.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence


# --------------------------------------------------------------------------- #
# Lightweight, dependency-free inputs (so this module imports without torch)
# --------------------------------------------------------------------------- #
@dataclass
class ReportInputs:
    classification_label: str = "Normal"
    prob_pneumonia: float = 0.0
    boxes: Sequence[Sequence[float]] = field(default_factory=list)
    box_scores: Sequence[float] = field(default_factory=list)
    image_width: int = 1
    image_height: int = 1
    lung_area_frac: float = 0.0
    quality_metrics: Optional[dict] = None
    demo_mode: bool = False
    patient_id: str = "ANON"
    study_date: Optional[str] = None
    view: str = "PA"


def _zone(cx_frac: float, cy_frac: float) -> str:
    """Map a normalized box centre to a radiographic zone description."""
    side = "right lung" if cx_frac < 0.5 else "left lung"   # patient's R is image L
    if cy_frac < 0.34:
        band = "upper zone"
    elif cy_frac < 0.67:
        band = "mid zone"
    else:
        band = "lower zone"
    return f"{side} {band}"


def _describe_boxes(inp: ReportInputs) -> List[str]:
    out = []
    for (x1, y1, x2, y2), s in zip(inp.boxes, inp.box_scores):
        cx = ((x1 + x2) / 2) / max(inp.image_width, 1)
        cy = ((y1 + y2) / 2) / max(inp.image_height, 1)
        area_frac = ((x2 - x1) * (y2 - y1)) / max(inp.image_width * inp.image_height, 1)
        extent = "focal" if area_frac < 0.04 else ("patchy" if area_frac < 0.12 else "extensive")
        out.append(f"{extent} airspace opacity in the {_zone(cx, cy)} "
                   f"(detector confidence {s:.0%})")
    return out


def build_report(inp: ReportInputs) -> dict:
    """Return a dict with each report section as a string, plus a joined 'text'."""
    date = inp.study_date or datetime.now().strftime("%Y-%m-%d")
    positive = inp.classification_label.lower() == "pneumonia"
    findings_list = _describe_boxes(inp)

    # ---- TECHNIQUE ----
    technique = (f"Frontal ({inp.view}) chest radiograph. "
                 "Digital image; AI decision-support pre-read applied "
                 "(classification, opacity detection, lung segmentation).")

    # ---- FINDINGS ----
    findings = []
    if inp.lung_area_frac > 0:
        findings.append(
            f"Lung fields segmented; aerated lung occupies ~{inp.lung_area_frac*100:.0f}% "
            "of the image area (used to localise and bound findings)."
        )
    if positive:
        if findings_list:
            findings.append("Airspace opacity identified: " + "; ".join(findings_list) + ".")
        else:
            findings.append("Increased airspace opacity suggestive of consolidation; "
                            "no discrete focus localised by the detector.")
        findings.append("No large pleural effusion or pneumothorax flagged by the model "
                        "(not specifically assessed — review directly).")
    else:
        findings.append("No focal consolidation, airspace opacity, or "
                        "features of pneumonia flagged by the model.")
        findings.append("Cardiomediastinal contour and bony thorax not specifically "
                        "assessed by this pipeline.")

    # ---- IMPRESSION ----
    conf = inp.prob_pneumonia if positive else (1 - inp.prob_pneumonia)
    if positive:
        impression = (f"1. Findings compatible with PNEUMONIA "
                      f"(model probability {inp.prob_pneumonia:.0%}, {_certainty(conf)}).")
        if findings_list:
            impression += " Distribution as described above."
    else:
        impression = (f"1. No radiographic evidence of pneumonia "
                      f"(model probability of pneumonia {inp.prob_pneumonia:.0%}, "
                      f"{_certainty(conf)}).")

    # ---- RECOMMENDATION ----
    if positive:
        recommendation = ("Correlate clinically (fever, cough, WBC, CRP). "
                          "Consider follow-up radiograph after treatment to confirm "
                          "resolution. Radiologist review required before action.")
    else:
        recommendation = ("If clinical suspicion for infection is high, correlate with "
                          "laboratory findings and consider short-interval follow-up or CT. "
                          "Radiologist review required before action.")

    # ---- QUALITY NOTE ----
    quality_note = ""
    if inp.quality_metrics:
        q = inp.quality_metrics
        quality_note = (f"Image-quality enhancement applied: sharpness "
                        f"{q.get('sharpness_gain_pct', 0):+.0f}%, contrast "
                        f"{q.get('contrast_gain_pct', 0):+.0f}% versus original.")

    disclaimer = (
        "AI-GENERATED DRAFT — NOT A FINAL DIAGNOSIS. This report was produced by an "
        "automated decision-support pipeline and must be verified and signed by a "
        "qualified radiologist before any clinical use."
    )
    if inp.demo_mode:
        disclaimer = ("DEMO MODE — one or more models are running on untrained/"
                      "pretrained-only weights. Outputs are illustrative and NOT "
                      "clinically valid. " + disclaimer)

    sections = {
        "header": f"CHEST RADIOGRAPH — AI PRE-READ\nPatient ID: {inp.patient_id}    "
                  f"Study date: {date}    View: {inp.view}",
        "technique": technique,
        "findings": " ".join(findings),
        "impression": impression,
        "recommendation": recommendation,
        "quality_note": quality_note,
        "disclaimer": disclaimer,
    }

    text_parts = [
        sections["header"],
        "",
        "TECHNIQUE:\n" + sections["technique"],
        "",
        "FINDINGS:\n" + sections["findings"],
    ]
    if quality_note:
        text_parts += ["", "IMAGE QUALITY:\n" + quality_note]
    text_parts += [
        "",
        "IMPRESSION:\n" + sections["impression"],
        "",
        "RECOMMENDATION:\n" + sections["recommendation"],
        "",
        "-" * 70,
        sections["disclaimer"],
    ]
    sections["text"] = "\n".join(text_parts)
    return sections


def _certainty(p: float) -> str:
    if p >= 0.90:
        return "high confidence"
    if p >= 0.70:
        return "moderate confidence"
    if p >= 0.55:
        return "low confidence"
    return "indeterminate"


# convenience adapter from the inference dataclasses
def report_from_results(classification, detection, segmentation,
                        image_width, image_height, quality_metrics=None,
                        patient_id="ANON", view="PA") -> dict:
    demo = bool(getattr(classification, "demo", False)
                or getattr(detection, "demo", False)
                or getattr(segmentation, "demo", False))
    inp = ReportInputs(
        classification_label=classification.label,
        prob_pneumonia=classification.prob_pneumonia,
        boxes=detection.boxes,
        box_scores=detection.scores,
        image_width=image_width,
        image_height=image_height,
        lung_area_frac=segmentation.lung_area_frac,
        quality_metrics=quality_metrics,
        demo_mode=demo,
        patient_id=patient_id,
        view=view,
    )
    return build_report(inp)
