Place trained weights here. Filenames must match config.py:

  classifier_densenet121.pt   <- from src/train/train_classifier.py
  detector_fasterrcnn.pt      <- from src/train/train_detector.py
  segmenter_unet.pt           <- from src/train/train_segmenter.py

If a file is missing, that model runs in DEMO mode:
  - classifier / segmenter : ImageNet-pretrained backbone + untrained head
  - detector               : COCO-pretrained Faster R-CNN
Demo outputs are clearly flagged in the app and report and are NOT clinically valid.
