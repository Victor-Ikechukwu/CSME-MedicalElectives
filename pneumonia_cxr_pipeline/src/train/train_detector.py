"""
Train the lung-opacity detector (Faster R-CNN) on RSNA bounding boxes.

Usage:
    python -m src.train.train_detector --epochs 15 --batch-size 4
Weights saved to weights/detector_fasterrcnn.pt
"""
from __future__ import annotations

import argparse

from config import CFG, RSNA, WEIGHTS_DIR, device


def main():
    import torch
    from torch.utils.data import DataLoader, random_split
    from tqdm import tqdm

    from src.data.rsna_dataset import RSNADetection, detection_collate
    from src.data.transforms import detection_transforms
    from src.models.detector import build_detector

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-3)
    args = ap.parse_args()

    dev = device()
    full = RSNADetection(RSNA["train_images"], RSNA["labels_csv"],
                         transform=detection_transforms(train=True))
    n_val = int(len(full) * CFG.train.val_split)
    n_train = len(full) - n_val
    g = torch.Generator().manual_seed(CFG.train.seed)
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=g)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=CFG.train.num_workers,
                          collate_fn=detection_collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=CFG.train.num_workers,
                        collate_fn=detection_collate)

    model = build_detector(CFG.detector, pretrained=True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=8, gamma=0.1)

    out_path = WEIGHTS_DIR / CFG.detector.weights_file
    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for imgs, targets in tqdm(train_dl, desc=f"train {epoch+1}/{args.epochs}"):
            imgs = [im.to(dev) for im in imgs]
            targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            optim.zero_grad()
            loss.backward()
            optim.step()
        sched.step()

        # validation loss (model must be in train mode to return losses)
        model.train()
        val_loss, n = 0.0, 0
        with torch.no_grad():
            for imgs, targets in val_dl:
                imgs = [im.to(dev) for im in imgs]
                targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
                ld = model(imgs, targets)
                val_loss += float(sum(ld.values()))
                n += 1
        val_loss /= max(n, 1)
        print(f"epoch {epoch+1}: val loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "val_loss": val_loss}, out_path)
            print(f"  saved -> {out_path}")

    print(f"Done. Best val loss={best_val:.4f}")


if __name__ == "__main__":
    main()
