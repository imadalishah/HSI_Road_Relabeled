"""
rgbNirAlignment.py  --  apply the original RGB -> NIR transforms
====================================================================================

HSI-Road RGB images (3 x 704 x 1280) and NIR cubes (25 x 192 x 384) are not
pixel-aligned. We registered every RGB image onto the NIR grid and release one
2x3 affine per scene in `alignment_transforms.csv`. This script applies those
transforms to the ORIGINAL HSI-Road RGB images, reproducing the registered RGB
(RGB_reg) used in the paper pixel for pixel.

Note:
1) The registered 6-class masks are provided in the repository and do not need
to be generated.
2) This code does not estimate a registration.
3) Per scene: resize to target size (bicubic) -> warpAffine(M) (bicubic, reflected
border). Scenes with is_identity == True (no transform found) are only resized.

Output: {rgb-output-dir}/{id}_rgb.tif   H x W x 3 uint8, 192 x 384 (RGB_reg)

Usage
-----
    python rgbNirAlignment.py \
        --transforms      alignment_transforms.csv \
        --images-dir      hsi_road/images \
        --rgb-output-dir  data/images/aligned

    Options:
      --ids 000000 000001 ...    only these scenes (IDs, or a text file with one ID per line)
      --reference-rgb DIR        compare output RGB with {id}_rgb.tif in DIR, pixel by pixel
      --checkerboard-dir DIR     write RGB/NIR checkerboard overlays (reads {id}_nir.tif from
                                 --nir-dir, default --images-dir)

Transform file
--------------
CSV with one row per scene. Required columns:
    image_id, a00, a01, a02, a10, a11, a12, target_width, target_height
where M = [[a00, a01, a02], [a10, a11, a12]] maps the RESIZED RGB
(target_width x target_height) onto the NIR grid. Optional columns used here:
    is_identity          True -> resize only, no warp
    nir_channels_used    e.g. "0|14|23", NIR bands averaged for checkerboards

Requirements: numpy, opencv-python, tifffile
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import tifffile

AFFINE_KEYS = ["a00", "a01", "a02", "a10", "a11", "a12"]
DEFAULT_NIR_CHANNELS = [0, 14, 23]


# transform file
def _parse_float(s: str) -> float:
    s = (s or "").strip()
    return float("nan") if s == "" or s.lower() == "nan" else float(s)


def load_transforms(path: Path) -> Dict[str, dict]:
    """image_id -> {affine (2x3 float64), target_size (W, H), is_identity, nir_channels}"""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in ["image_id", "target_width", "target_height"] + AFFINE_KEYS
                   if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"{path}: missing column(s) {missing}")
        table = {}
        for row in reader:
            iid = row["image_id"].strip()
            vals = [_parse_float(row[k]) for k in AFFINE_KEYS]
            if any(math.isnan(v) for v in vals):
                print(f"[transforms] WARNING {iid}: empty affine, skipped")
                continue
            affine = np.array(vals, dtype=np.float64).reshape(2, 3)
            ident = (row.get("is_identity") or "").strip().lower()
            chans = (row.get("nir_channels_used") or "").strip()
            table[iid] = {
                "affine": affine,
                "target_size": (int(row["target_width"]), int(row["target_height"])),
                "is_identity": ident == "true" if ident else bool(np.array_equal(affine, np.eye(2, 3))),
                "nir_channels": [int(c) for c in chans.split("|")] if chans else DEFAULT_NIR_CHANNELS,
            }
    return table


# I/O
def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        return tifffile.imread(str(path))
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is not None and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def to_hwc(img: np.ndarray, channels=(3,)) -> np.ndarray:
    """HSI-Road stores images channels-first (C, H, W); OpenCV needs (H, W, C)."""
    if img.ndim == 3 and img.shape[0] in channels and img.shape[-1] not in channels:
        return np.transpose(img, (1, 2, 0))
    return img


# warping
def register_rgb(rgb: np.ndarray, rec: dict) -> np.ndarray:
    size = rec["target_size"]
    out = cv2.resize(to_hwc(rgb), size, interpolation=cv2.INTER_CUBIC)
    if rec["is_identity"]:
        return out
    return cv2.warpAffine(out, rec["affine"], size,
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def checkerboard(rgb_u8: np.ndarray, nir_u8_rgb: np.ndarray, rows: int = 3, cols: int = 5) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    out = rgb_u8.copy()
    bh, bw = h // rows, w // cols
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2:
                out[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw] = nir_u8_rgb[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
    return out


def select_ids(all_ids: List[str], ids_arg: Optional[List[str]]) -> List[str]:
    if not ids_arg:
        return sorted(all_ids)
    wanted: List[str] = []
    for item in ids_arg:
        p = Path(item)
        wanted.extend(p.read_text().split() if p.is_file() else [item])
    known = set(all_ids)
    unknown = [i for i in wanted if i not in known]
    if unknown:
        print(f"[ids] WARNING no transform for {len(unknown)} ID(s): {unknown[:10]}")
    return [i for i in wanted if i in known]


# main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transforms", required=True, type=Path, help="alignment_transforms.csv")
    ap.add_argument("--images-dir", required=True, type=Path,
                    help="Folder with original HSI-Road {id}_rgb.tif")
    ap.add_argument("--rgb-output-dir", type=Path, default=Path("aligned"),
                    help="Output folder for registered RGB (default: ./aligned)")
    ap.add_argument("--rgb-suffix", default="_rgb.tif")
    ap.add_argument("--nir-suffix", default="_nir.tif")
    ap.add_argument("--ids", nargs="+", help="Only these scene IDs, or a text file with one ID per line")
    ap.add_argument("--reference-rgb", type=Path, help="Compare output RGB with {id}_rgb.tif here")
    ap.add_argument("--checkerboard-dir", type=Path, help="Write RGB/NIR checkerboard overlays here")
    ap.add_argument("--nir-dir", type=Path, help="NIR folder for checkerboards (default: --images-dir)")
    args = ap.parse_args(argv)

    table = load_transforms(args.transforms)
    ids = select_ids(list(table), args.ids)
    print(f"[transforms] {len(table)} loaded from {args.transforms}; processing {len(ids)} scene(s)")

    args.rgb_output_dir.mkdir(parents=True, exist_ok=True)
    if args.checkerboard_dir:
        args.checkerboard_dir.mkdir(parents=True, exist_ok=True)

    n_rgb = 0
    missing: List[str] = []
    rgb_cmp = []  # (id, identical, n_diff_pixels, max_abs_diff)

    for k, iid in enumerate(ids, 1):
        rec = table[iid]

        rgb_path = args.images_dir / f"{iid}{args.rgb_suffix}"
        if not rgb_path.exists():
            missing.append(str(rgb_path))
        else:
            reg = register_rgb(load_image(rgb_path), rec)
            tifffile.imwrite(str(args.rgb_output_dir / f"{iid}_rgb.tif"), reg)
            n_rgb += 1

            if args.reference_rgb:
                ref_p = args.reference_rgb / f"{iid}_rgb.tif"
                if ref_p.exists():
                    ref = to_hwc(tifffile.imread(str(ref_p)))
                    if ref.shape != reg.shape:
                        rgb_cmp.append((iid, False, -1, float("nan")))
                    else:
                        d = np.abs(ref.astype(np.int64) - reg.astype(np.int64))
                        n = int(np.count_nonzero(d.reshape(d.shape[0], d.shape[1], -1).max(axis=-1)))
                        rgb_cmp.append((iid, n == 0, n, float(d.max())))
                else:
                    missing.append(str(ref_p))

            if args.checkerboard_dir:
                nir_p = (args.nir_dir or args.images_dir) / f"{iid}{args.nir_suffix}"
                if nir_p.exists():
                    nir = to_hwc(load_image(nir_p), (25, 31, 50)).astype(np.float32)
                    nir_ref = nir[:, :, rec["nir_channels"]].mean(axis=2)
                    nir_u8 = cv2.normalize(nir_ref, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    rgb_u8 = cv2.normalize(reg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    board = checkerboard(rgb_u8, cv2.cvtColor(nir_u8, cv2.COLOR_GRAY2RGB))
                    cv2.imwrite(str(args.checkerboard_dir / f"{iid}_checkerboard.jpg"),
                                cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
                else:
                    missing.append(str(nir_p))

        if k % 250 == 0 or k == len(ids):
            print(f"[progress] {k}/{len(ids)}")

    print(f"[done] registered RGB: {n_rgb} -> {args.rgb_output_dir}")
    if missing:
        print(f"[warning] {len(missing)} file(s) not found, e.g.:")
        for m in missing[:10]:
            print(f"    {m}")

    status = 0
    if rgb_cmp:
        same = sum(1 for c in rgb_cmp if c[1])
        print(f"[verify] RGB: {same}/{len(rgb_cmp)} identical to reference")
        for iid, ok, n, mx in rgb_cmp:
            if not ok:
                print(f"    {iid}: " + ("shape differs" if n < 0 else f"{n} pixel(s) differ, max |diff| = {mx:g}"))
        status = int(same != len(rgb_cmp))
    return status


if __name__ == "__main__":
    sys.exit(main())
