# Alignment Pipeline Output

Store aligned outputs from the RGB-to-NIR alignment pipeline in this directory.

## File Naming Convention

Each sample uses a 6-digit zero-padded base ID (e.g., `000000`) with three paired files:

- `<id>_mask.png` — Aligned multi-class segmentation mask (PNG)
- `<id>_nir.tif` — Original near-infrared (NIR) reference image (GeoTIFF / TIFF)
- `<id>_rgb.tif` — Registered RGB image aligned into the NIR frame (GeoTIFF / TIFF)

### Example Structure

```text
.
├── 000000_mask.png  # New aligned multi-class masks
├── 000000_nir.tif    # Original NIR
└── 000000_rgb.tif    # New registered (RGB-to-NIR) image
```

## Format & Alignment Notes

- **Spatial alignment:** `<id>_rgb.tif` and `<id>_mask.png` are reprojected to match the pixel grid and extent of `<id>_nir.tif`.
- **Mask values:** Single-channel integer pixel labels:

| Value | Class |
|---|---|
| `0` | Background (`Bkg.`)|
| `1` | Asphalt |
| `2` | Concrete (`Conc.`) |
| `3` | Dirt |
| `4` | Water |
| `5` | Grass |

## Adding New Extracted Data

1. Run the alignment pipeline targeting this folder (or copy outputs here, keeping all three `<id>` files paired).
