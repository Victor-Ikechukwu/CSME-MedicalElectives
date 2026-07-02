"""
Train the pneumonia classifier on RSNA (Normal vs Pneumonia).

Usage:
    python -m src.train.train_classifier --epochs 20 --batch-size 16
Weights are saved to weights/classifier_densenet121.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from config import CFG, RSNA, WEIGHTS_DIR, device


def main():
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, random_split
    from sklearn.metrics import roc_auc_score
    from tqdm import tqdm

    from src.data.rsna_dataset import RSNAClassification
    from src.data.transforms import classification_transforms
    from src.models.classifier import build_classifier

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=CFG.train.epochs)
    ap.add_argument("--batch-size", type=int, default=CFG.train.batch_size)
    ap.add_argument("--lr", type=float, default=CFG.train.lr)
    args = ap.parse_args()

    dev = device()
    full = RSNAClassification(RSNA["train_images"], RSNA["labels_csv"],
                              transform=classification_transforms(train=True))
    n_val = int(len(full) * CFG.train.val_split)
    n_train = len(full) - n_val
    g = torch.Generator().manual_seed(CFG.train.seed)
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=g)
    val_ds.dataset.transform = classification_transforms(train=False)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=CFG.train.num_workers, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=CFG.train.num_workers, pin_memory=True)

    model = build_classifier(CFG.classifier, pretrained=True).to(dev)

    # class imbalance: RSNA is ~ 3:1 normal:pneumonia -> weight the loss
    labels = np.array([lbl for _, lbl in full.samples])
    w = torch.tensor([1.0 / max((labels == c).sum(), 1) for c in range(CFG.classifier.num_classes)],
                     dtype=torch.float32)
    w = (w / w.sum() * CFG.classifier.num_classes).to(dev)
    criterion = torch.nn.CrossEntropyLoss(weight=w)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=CFG.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best_auc = 0.0
    out_path = WEIGHTS_DIR / CFG.classifier.weights_file
    for epoch in range(args.epochs):
        model.train()
        for imgs, ys in tqdm(train_dl, desc=f"train {epoch+1}/{args.epochs}"):
            imgs, ys = imgs.to(dev), ys.to(dev)
            optim.zero_grad()
            loss = criterion(model(imgs), ys)
            loss.backward()
            optim.step()
        sched.step()

        model.eval()
        probs, gts = [], []
        with torch.no_grad():
            for imgs, ys in val_dl:
                p = torch.softmax(model(imgs.to(dev)), 1)[:, 1].cpu().numpy()
                probs.extend(p.tolist())
                gts.extend(ys.numpy().tolist())
        auc = roc_auc_score(gts, probs) if len(set(gts)) > 1 else float("nan")
        print(f"epoch {epoch+1}: val AUC={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "auc": auc}, out_path)
            print(f"  saved -> {out_path} (AUC {auc:.4f})")

    print(f"Done. Best val AUC={best_auc:.4f}")


if __name__ == "__main__":
    main()
