"""
train.py
-------
Runs UNet / DeepLabV3+ / SegFormer training for every modality:
    orig_relabel_RGB, align_relabel_RGB, relabel_NIR and Fusion_Align_Rel

Usage
-----
    python train.py                                    # run everything
    python train.py --modalities aligned_RGB NIR_only  # subset of modalities
    python train.py --architectures unet segformer     # subset of architectures
    python train.py --dry-run                          # sanity-check data loading only

All hyperparameters (LR, epochs, batch size, loss weights, optimizer, ...)
are pulled from `config.HP` and are NOT touched per-run — only structural
attributes (in_channels, image folders, native resolution, encoder name)
differ, and those come from `config.MODALITIES`.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import HP, MODALITIES, ARCHITECTURES, MODALITIES_LIST
from datasets import HSIRoadDataset, load_splits
from models_factory import build_model
from engine import train_model, evaluate, predict_and_save


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def build_loaders(modality_key: str):
    modality = MODALITIES[modality_key]
    stems = HSIRoadDataset.discover_stems(modality)
    if len(stems) == 0:
        raise RuntimeError(
            f"No samples found for modality '{modality_key}'. Check that "
            f"config.datasetConfig paths and filename suffixes match your files."
        )
    train_stems, val_stems, test_stems = load_splits(
        HP.SPLITS_FILE, available_stems=stems
    )
    print(f"[{modality_key}] total={len(stems)} train={len(train_stems)} "
          f"val={len(val_stems)} test={len(test_stems)}")

    train_ds = HSIRoadDataset(modality, train_stems, train=True)
    val_ds = HSIRoadDataset(modality, val_stems, train=False)
    test_ds = HSIRoadDataset(modality, test_stems, train=False)

    train_loader = DataLoader(train_ds, batch_size=HP.BATCH_SIZE, shuffle=True, num_workers=HP.NUM_WORKERS,
                              pin_memory=torch.cuda.is_available(), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=HP.BATCH_SIZE, shuffle=False, num_workers=HP.NUM_WORKERS,
                            pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=HP.BATCH_SIZE, shuffle=False, num_workers=HP.NUM_WORKERS,
                             pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, test_loader

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modalities", nargs="+", default=MODALITIES_LIST,
                        choices=list(MODALITIES.keys()))
    parser.add_argument("--architectures", nargs="+", default=ARCHITECTURES,
                         choices=ARCHITECTURES)
    parser.add_argument("--dry-run", action="store_true",
                         help="Only build datasets/loaders and print shapes, no training.")
    args = parser.parse_args()

    set_seed(HP.SEED)
    device = HP.DEVICE if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    results = {}

    for modality_key in args.modalities:
        train_loader, val_loader, test_loader = build_loaders(modality_key)
        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0
        assert len(test_loader.dataset) > 0

        if args.dry_run:
            imgs, masks, stems = next(iter(train_loader))
            print(f"[{modality_key}] batch image shape={tuple(imgs.shape)} "
                  f"mask shape={tuple(masks.shape)} mask unique={torch.unique(masks).tolist()}")

            print(f"Images : {imgs.shape}, Image dtype : {imgs.dtype} \t|\t Masks  : {masks.shape}, Mask dtype  : {masks.dtype}")
            print(f"Sample stem : {stems[0]}")
            continue

        for arch in args.architectures:
            run_name = f"{modality_key}__{arch}"
            print(f"\n{'=' * 70}\nSTARTING RUN: {run_name}\n{'=' * 70}")

            model = build_model(arch, MODALITIES[modality_key], MODALITIES[modality_key].out_classes)
            best_ckpt_path, best_val_iou = train_model(model, train_loader, val_loader, run_name,
                                                       MODALITIES[modality_key].out_classes, device)

            # reload best checkpoint for test-set evaluation
            ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            test_metrics = evaluate(model, test_loader, device, MODALITIES[modality_key].out_classes)

            # Run inference on the test set with the best weights, saving
            # colormapped predictions and a per-image metrics CSV
            # (mIoU, mF1, and per-class IoU/F1) alongside the checkpoint.
            run_output_dir = os.path.join(HP.OUTPUT_DIR, run_name)
            pred_summary = predict_and_save(
                model,
                test_loader,
                device,
                MODALITIES[modality_key].out_classes,
                run_output_dir,
                class_names=MODALITIES[modality_key].class_names,
                class_colors=MODALITIES[modality_key].class_colors,
            )

            print(f"[{run_name}] BEST val_iou={best_val_iou:.4f} | "
                  f"TEST loss={test_metrics['loss']:.4f} iou={test_metrics['iou']:.4f} "
                  f"f1={test_metrics['f1']:.4f}")
            print(f"[{run_name}] Predictions saved to {pred_summary['predictions_dir']} | "
                  f"per-image metrics CSV: {pred_summary['csv_path']} | "
                  f"mIoU={pred_summary['mIoU']:.4f} mF1={pred_summary['mF1']:.4f}")

            results[run_name] = {
                "best_val_iou": best_val_iou,
                "test": test_metrics,
                "test_predictions": pred_summary,
                "checkpoint": best_ckpt_path,
            }

            # Save a per-run summary alongside the predictions folder
            run_summary_path = os.path.join(run_output_dir, "summary.json")
            with open(run_summary_path, "w") as f:
                json.dump(results[run_name], f, indent=2)

            print(f"[{run_name}] Run summary written to {run_summary_path}")

    if not args.dry_run:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = os.path.join(HP.OUTPUT_DIR, f"summary_{timestamp}.json")

        os.makedirs(HP.OUTPUT_DIR, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nAll runs complete. Summary written to {summary_path}")



if __name__ == "__main__":
    main()
