"""
datasets.py

Dataset utilities for the HSI Road Segmentation project.
"""

import os
import random
from glob import glob

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset
import json


class HSIRoadDataset(Dataset):

    def __init__(self, modality, stems, train=False):

        self.modality = modality
        self.stems = sorted(stems)
        self.train = train

    
    # Discover available samples
    @staticmethod
    def discover_stems(modality):

        image_dir = modality.image_dir
        suffix = modality.image_suffix

        files = glob(os.path.join(image_dir, "*" + suffix))

        stems = []
        for f in files:
            name = os.path.basename(f)
            stem = name.replace(suffix, "")
            stems.append(stem)

        return sorted(stems)

    
    # Reading helpers
    def _read_image(self, path, expected_channels):

        img = tifffile.imread(path)
        img = img.astype(np.float32)

        if img.ndim == 2:
            img = img[np.newaxis, ...]

        elif img.ndim == 3:
            if img.shape[0] == expected_channels:
                pass  # already (C, H, W)
            elif img.shape[-1] == expected_channels:
                img = np.transpose(img, (2, 0, 1))
            else:
                raise ValueError(
                    f"Cannot determine channel layout for {path}: "
                    f"shape={img.shape}, expected {expected_channels} channels."
                )

        return img

    def _read_mask(self, path):

        if path.endswith(".png"):
            mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        else:
            mask = tifffile.imread(path)

        mask = mask.astype(np.int64)

        return mask

    # Dataset interface
    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):

        stem = self.stems[index]

        # Fusion modality (RGB + NIR combined) — detected by presence of a
        # nir_dir, not by a magic in_channels number.
        if self.modality.nir_dir is not None:

            rgb_path = os.path.join(
                self.modality.image_dir, stem + self.modality.image_suffix,
            )
            nir_path = os.path.join(
                self.modality.nir_dir, stem + self.modality.nir_suffix,
            )

            for p in [rgb_path, nir_path]:
                if not os.path.exists(p):
                    raise FileNotFoundError(p)

            rgb = self._read_image(rgb_path, expected_channels=self.modality.rgb_channels)
            nir = self._read_image(nir_path, expected_channels=self.modality.nir_channels)

            image = np.concatenate([rgb, nir], axis=0)

        # Single modality
        else:
            image_path = os.path.join(self.modality.image_dir, stem + self.modality.image_suffix, )
            image = self._read_image(image_path, expected_channels=self.modality.in_channels)

        # Mask
        mask_path = os.path.join(self.modality.mask_dir, stem + self.modality.mask_suffix, )

        if not os.path.exists(mask_path):
            raise FileNotFoundError(mask_path)

        mask = self._read_mask(mask_path)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # Optional augmentation
        if self.train:
            if random.random() < 0.5:
                image = image[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()

            if random.random() < 0.5:
                image = image[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()

        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).long()

        return image, mask, stem



# Dataset split
def load_splits(splits_path, available_stems=None):
    """
    Load train/val/test scene-stem lists from a pre-generated splits JSON
    (see hsi_road_datasplits.json), instead of computing a random split.

    Parameters
    ----------
    splits_path : str
        Path to the JSON file with structure:
            {"splits": {"train": {"scenes": [...]}, "val": {...}, "test": {...}}}

    available_stems : iterable of str, optional
        Stems actually discovered on disk for a given modality
        (e.g. via HSIRoadDataset.discover_stems). If provided, the loaded
        splits are intersected with this set and any JSON stems missing on
        disk are reported rather than silently causing FileNotFoundErrors
        later during training.

    Returns
    -------
    (train_stems, val_stems, test_stems) : tuple of sorted lists
    """

    with open(splits_path, "r") as f:
        data = json.load(f)

    splits = data["splits"]
    train = list(splits["train"]["scenes"])
    val = list(splits["val"]["scenes"])
    test = list(splits["test"]["scenes"])

    # Sanity-check for accidental overlap between splits
    sets = {"train": set(train), "val": set(val), "test": set(test)}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(
                f"Splits file '{splits_path}' has {len(overlap)} scene(s) "
                f"appearing in both '{a}' and '{b}': {sorted(overlap)[:5]}..."
            )

    if available_stems is not None:
        available = set(available_stems)

        def _filter(name, stems):
            missing = set(stems) - available
            if missing:
                print(
                    f"[load_splits] WARNING: {len(missing)} '{name}' scene(s) "
                    f"from {splits_path} were not found on disk and will be "
                    f"skipped, e.g. {sorted(missing)[:5]}"
                )
            return sorted(set(stems) & available)

        train = _filter("train", train)
        val = _filter("val", val)
        test = _filter("test", test)
    else:
        train, val, test = sorted(train), sorted(val), sorted(test)

    return train, val, test