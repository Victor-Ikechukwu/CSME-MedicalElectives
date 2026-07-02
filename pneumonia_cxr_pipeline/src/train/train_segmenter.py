"""
Train the lung segmenter (U-Net) on a lung-mask dataset
(Montgomery / Shenzhen / JSRT converted to image+mask PNGs).

Usage:
    python -m src.train.train_segmenter --epochs 40 --batch-size 8
Weights saved to weights/segmenter_unet.pt
"""
from __future__ import annotations

import argparse

from config import CFG, LUNG_SEG, WEIGHTS_DIR, device


def dice_score(logits, target, thr=0.5, eps=1e-6):
    import torch
    prob = (torch.sigmoid(logits) >= thr).float()
    num = 2 * (prob * target).sum(dim=(1, 2, 3)) + eps
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (num / den).mean().item()


def main():
    import torch
    from torch.utils.data import DataLoader, random_split
    from tqdm import tqdm

    from src.data.rsna_dataset import LungSegmentation
    from src.data.transforms import segmentation_transforms
    from src.models.segmenter import build_segmenter, bce_dice_loss

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    dev = device()
    full = LungSegmentation(LUNG_SEG["images"], LUNG_SEG["masks"],
                            transform=segmentation_transforms(train=True))
    n_val = int(len(full) * CFG.train.val_split)
    n_train = len(full) - n_val
    g = torch.Generator().manual_seed(CFG.train.seed)
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=g)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=CFG.train.num_workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=CFG.train.num_workers)

    model = build_segmenter(CFG.segmenter).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=CFG.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    out_path = WEIGHTS_DIR / CFG.segmenter.weights_file
    best_dice = 0.0
    for epoch in range(args.epochs):
        model.train()
        for imgs, masks in tqdm(train_dl, desc=f"train {epoch+1}/{args.epochs}"):
            imgs, masks = imgs.to(dev), masks.to(dev)
            optim.zero_grad()
            loss = bce_dice_loss(model(imgs), masks)
            loss.backward()
            optim.step()
        sched.step()

        model.eval()
        dices, n = 0.0, 0
        with torch.no_grad():
            for imgs, masks in val_dl:
                imgs, masks = imgs.to(dev), masks.to(dev)
                dices += dice_score(model(imgs), masks)
                n += 1
        dice = dices / max(n, 1)
        print(f"epoch {epoch+1}: val Dice={dice:.4f}")
        if dice > best_dice:
            best_dice = dice
            torch.save({"model": model.state_dict(), "dice": dice}, out_path)
            print(f"  saved -> {out_path}")

    print(f"Done. Best val Dice={best_dice:.4f}")


if __name__ == "__main__":
    main()
