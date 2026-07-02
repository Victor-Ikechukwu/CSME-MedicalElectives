"""
Command-line inference: run the full pipeline on a single image and print a report.

Usage:
    python predict_cli.py path/to/cxr.dcm --patient-id P001 --save-report out.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Pneumonia CXR pipeline (CLI)")
    ap.add_argument("image", help="Path to CXR (DICOM/PNG/JPG)")
    ap.add_argument("--patient-id", default="ANON")
    ap.add_argument("--view", default="PA")
    ap.add_argument("--enhance", action="store_true", help="Run AI on enhanced image")
    ap.add_argument("--save-report", default=None)
    args = ap.parse_args()

    from src.utils.io import read_image, to_rgb
    from src.models import enhancement as enh
    from src.inference.predict import CXRPredictor
    from src.report.report_generator import report_from_results

    rgb = to_rgb(read_image(args.image))
    enhanced = to_rgb(enh.enhance_pipeline(rgb))
    q = enh.quality_report(rgb, enhanced)
    ai_input = enhanced if args.enhance else rgb

    pred = CXRPredictor()
    clf = pred.classify(ai_input)
    det = pred.detect(ai_input)
    seg = pred.segment(ai_input)

    h, w = ai_input.shape[:2]
    report = report_from_results(clf, det, seg, image_width=w, image_height=h,
                                 quality_metrics=q, patient_id=args.patient_id,
                                 view=args.view)
    print(report["text"])
    if args.save_report:
        Path(args.save_report).write_text(report["text"], encoding="utf-8")
        print(f"\nSaved report -> {args.save_report}")


if __name__ == "__main__":
    main()
