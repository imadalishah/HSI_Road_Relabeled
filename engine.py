"""
engine.py

Training and evaluation.
"""

import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from config import HP
import cv2
import csv

def _generate_colormap(num_classes, seed=42):
    """
    Deterministic, distinct-ish BGR color per class (for cv2.imwrite).
    Class 0 is fixed to black (typically background/"Others").
    Used as a fallback when no fixed class_colors are supplied.
    """
    rng = np.random.RandomState(seed)
    colors = rng.randint(40, 255, size=(num_classes, 3)).astype(np.uint8)
    colors[0] = np.array([0, 0, 0], dtype=np.uint8)
    return colors


def _build_colormap(num_classes, class_colors=None, seed=42):
    """
    class_colors, if given, is a list of (B, G, R) tuples of length
    num_classes (see ModalityConfig.class_colors). Falls back to an
    auto-generated colormap if not provided.
    """
    if class_colors is not None:
        if len(class_colors) != num_classes:
            raise ValueError(
                f"class_colors has {len(class_colors)} entries but "
                f"num_classes={num_classes}"
            )
        return np.array(class_colors, dtype=np.uint8)

    return _generate_colormap(num_classes, seed=seed)


def _mask_to_colormap(mask, colormap):
    """mask: (H, W) int array of class indices -> (H, W, 3) BGR uint8 image."""
    return colormap[mask]


def _per_image_class_metrics(pred, target, num_classes):
    """
    Compute per-class IoU and F1 for a single (H, W) prediction/target pair.
    A class absent from both pred and target for this image is scored as
    NaN (not applicable), not 0.0, so it doesn't drag down that image's
    mean when this image simply doesn't contain the class.
    """
    ious = np.full(num_classes, np.nan, dtype=np.float64)
    f1s = np.full(num_classes, np.nan, dtype=np.float64)

    for cls in range(num_classes):
        p = (pred == cls)
        t = (target == cls)

        if not t.any() and not p.any():
            continue  # class not relevant to this image at all

        intersection = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        ious[cls] = (intersection / union) if union > 0 else 0.0

        tp = intersection
        fp = np.logical_and(p, ~t).sum()
        fn = np.logical_and(~p, t).sum()
        denom = 2 * tp + fp + fn
        f1s[cls] = (2 * tp / denom) if denom > 0 else 0.0

    return ious, f1s


@torch.no_grad()
def predict_and_save(
    model,
    loader,
    device,
    num_classes,
    output_dir,
    class_names=None,
    class_colors=None,
):
    """
    Run inference on `loader`, and for every sample:
      - save a colormapped prediction PNG under {output_dir}/predictions/
      - write a row of per-image metrics (mIoU, mF1, per-class IoU/F1) to
        {output_dir}/metrics.csv

    class_colors, if given, is a list of (B, G, R) tuples of length
    num_classes (see ModalityConfig.class_colors) used for the PNGs.
    Falls back to an auto-generated colormap if not provided.

    Returns the aggregate (mean-over-images) mIoU/mF1, plus the CSV path.
    """

    if class_names is None:
        class_names = [f"class_{i}" for i in range(num_classes)]
    elif len(class_names) != num_classes:
        raise ValueError(
            f"class_names has {len(class_names)} entries but num_classes={num_classes}"
        )

    pred_dir = os.path.join(output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "metrics.csv")

    colormap = _build_colormap(num_classes, class_colors=class_colors)

    model.eval()

    fieldnames = (
        ["stem", "mIoU", "mF1"]
        + [f"IoU_{name}" for name in class_names]
        + [f"F1_{name}" for name in class_names]
    )

    all_mious = []
    all_mf1s = []

    total_intersection = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)
    total_tp = np.zeros(num_classes, dtype=np.int64)
    total_fp = np.zeros(num_classes, dtype=np.int64)
    total_fn = np.zeros(num_classes, dtype=np.int64)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for images, masks, stems in tqdm(loader, desc="Predicting on test set"):
            images = images.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                logits = model(images)
            preds = logits.argmax(1).cpu().numpy()
            targets = masks.numpy()


            for i, stem in enumerate(stems):
                pred = preds[i]
                target = targets[i]

                ious, f1s = _per_image_class_metrics(pred, target, num_classes)
                miou = float(np.nanmean(ious))
                mf1 = float(np.nanmean(f1s))
                all_mious.append(miou)
                all_mf1s.append(mf1)

                row = {"stem": stem, "mIoU": miou, "mF1": mf1}
                for cls_idx, name in enumerate(class_names):
                    p = (pred == cls_idx)
                    t = (target == cls_idx)
                    total_intersection[cls_idx] += np.logical_and(p, t).sum()
                    total_union[cls_idx] += np.logical_or(p, t).sum()
                    total_tp[cls_idx] += np.logical_and(p, t).sum()
                    total_fp[cls_idx] += np.logical_and(p, ~t).sum()
                    total_fn[cls_idx] += np.logical_and(~p, t).sum()
                    row[f"IoU_{name}"] = ious[cls_idx]
                    row[f"F1_{name}"] = f1s[cls_idx]
                writer.writerow(row)

                color_img = _mask_to_colormap(pred, colormap)
                cv2.imwrite(os.path.join(pred_dir, f"{stem}.png"), color_img)

    pooled_ious = np.where(total_union > 0, total_intersection / np.maximum(total_union, 1), np.nan)
    pooled_denom = 2 * total_tp + total_fp + total_fn
    pooled_f1s = np.where(pooled_denom > 0, 2 * total_tp / np.maximum(pooled_denom, 1), np.nan)

    summary = {
        "mIoU": float(np.mean(all_mious)) if all_mious else 0.0,  # mean-of-per-image-means (diagnostic)
        "mF1": float(np.mean(all_mf1s)) if all_mf1s else 0.0,  # mean-of-per-image-means (diagnostic)
        "pooled_mIoU": float(np.nanmean(pooled_ious)),  # dataset-level, report this
        "pooled_mF1": float(np.nanmean(pooled_f1s)),  # dataset-level, report this
        "per_class_pooled_IoU": {name: float(v) for name, v in zip(class_names, pooled_ious)},
        "per_class_pooled_F1": {name: float(v) for name, v in zip(class_names, pooled_f1s)},
        "csv_path": csv_path,
        "predictions_dir": pred_dir,
    }
    return summary

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    criterion = CombinedLoss(
        ce_weight=0.5,
        dice_weight=0.5
    )

    total_loss = 0.0

    # Initialize global accumulators for each class on the device
    total_intersection = torch.zeros(num_classes, device=device)
    total_union = torch.zeros(num_classes, device=device)

    total_tp = torch.zeros(num_classes, device=device)
    total_fp = torch.zeros(num_classes, device=device)
    total_fn = torch.zeros(num_classes, device=device)

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()

        pred = logits.argmax(1)

        # Accumulate raw pixel counts for each class
        # Accumulate raw pixel counts for each class
        for cls in range(num_classes):
            p = (pred == cls)
            t = (masks == cls)
            total_intersection[cls] += (p & t).sum()
            total_union[cls] += (p | t).sum()
            total_tp[cls] += (p & t).sum()
            total_fp[cls] += (p & ~t).sum()
            total_fn[cls] += (~p & t).sum()

    # Calculate final dataset-level metrics
    ious = []
    f1_scores = []

    for cls in range(num_classes):
        # Calculate Class IoU
        if total_union[cls] > 0:
            iou = total_intersection[cls] / total_union[cls]
            ious.append(iou.item())
        else:
            # Class never appears (as GT or pred) across the WHOLE loader
            # -> not applicable, exclude from the mean rather than scoring 0.
            ious.append(float("nan"))

        # Calculate Class F1
        denom = 2 * total_tp[cls] + total_fp[cls] + total_fn[cls]
        if denom > 0:
            f1 = (2 * total_tp[cls]) / denom
            f1_scores.append(f1.item())
        else:
            f1_scores.append(float("nan"))

    n = len(loader)

    return {
        "loss": total_loss / n,
        "iou": float(np.nanmean(ious)) if len(ious) > 0 else 0.0,
        "f1": float(np.nanmean(f1_scores)) if len(f1_scores) > 0 else 0.0,
    }

class DiceLoss(nn.Module):
    def __init__(self, weights=None, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.weights = weights

    def forward(self, logits, targets):

        probs = torch.softmax(logits, dim=1)

        targets_one_hot = torch.zeros_like(probs)
        targets_one_hot.scatter_(
            1,
            targets.unsqueeze(1),
            1
        )

        dims = (0, 2, 3)

        intersection = torch.sum(
            probs * targets_one_hot,
            dims
        )

        union = torch.sum(
            probs + targets_one_hot,
            dims
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            union + self.smooth
        )

        # No weights: normal mean Dice
        if self.weights is None:
            dice_loss = 1 - dice.mean()

        # Weighted Dice
        else:
            weights = torch.tensor(
                self.weights,
                device=logits.device,
                dtype=dice.dtype
            )

            dice_loss = 1 - (
                (dice * weights).sum() /
                weights.sum()
            )

        return dice_loss

class CombinedLoss(nn.Module):
    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)

        loss = (
                self.ce_weight * ce_loss +
                self.dice_weight * dice_loss
        )

        return loss

def train_model(
    model,
    train_loader,
    val_loader,
    run_name,
    num_classes,
    device,
):

    os.makedirs(HP.OUTPUT_DIR, exist_ok=True)

    ckpt_path = os.path.join(
        HP.OUTPUT_DIR,
        f"{run_name}.pth",
    )

    model.to(device)

    criterion = CombinedLoss(
        ce_weight=0.5,
        dice_weight=0.5
    )

    optimizer = AdamW(
        model.parameters(),
        lr=HP.LR,
        weight_decay=HP.WEIGHT_DECAY,
    )


    use_amp = getattr(HP, "USE_AMP", True) and device == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    best_iou = -1

    early_stopping = getattr(HP, "EARLY_STOPPING", False)
    es_patience = getattr(HP, "ES_PATIENCE", 50)
    epochs_no_improve = 0

    for epoch in range(HP.EPOCHS):

        model.train()

        running_loss = 0
        pbar = tqdm(train_loader)
        running_intersection = torch.zeros(num_classes, device=device)
        running_union = torch.zeros(num_classes, device=device)
        running_tp = torch.zeros(num_classes, device=device)
        running_fp = torch.zeros(num_classes, device=device)
        running_fn = torch.zeros(num_classes, device=device)
        for images, masks, _ in pbar:

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)

            pred = logits.argmax(1)
            for cls in range(num_classes):
                p, t = (pred == cls), (masks == cls)
                running_intersection[cls] += (p & t).sum()
                running_union[cls] += (p | t).sum()
                running_tp[cls] += (p & t).sum()
                running_fp[cls] += (p & ~t).sum()
                running_fn[cls] += (~p & t).sum()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            iou_now = (running_intersection / running_union.clamp(min=1)).mean().item()
            f1_now = (2 * running_tp / (2 * running_tp + running_fp + running_fn).clamp(min=1)).mean().item()
            pbar.set_description(
                f"Epoch {epoch + 1}/{HP.EPOCHS} Loss {loss.item():.4f} IoU {100*iou_now:.2f} F1 {100*f1_now:.2f}")

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            num_classes,
        )

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss {running_loss/len(train_loader):.4f} | "
            f"Val IoU {val_metrics['iou']:.4f}"
        )

        if val_metrics["iou"] > best_iou:

            best_iou = val_metrics["iou"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_iou": best_iou,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if early_stopping and epochs_no_improve >= es_patience:
            print(
                f"Early stopping at epoch {epoch + 1}: val IoU did not improve "
                f"for {epochs_no_improve} consecutive epochs "
                f"(best_iou={best_iou:.4f}, patience={es_patience})."
            )
            break

    return ckpt_path, best_iou