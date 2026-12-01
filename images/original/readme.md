# HSI-Road Extracted Data

Store extracted original near-infrared (NIR) and RGB `.tif` files from the [HSI-Road dataset](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road) in this directory.

## File Naming Convention

Each sample uses a zero-padded base ID (e.g., `000000`) with paired source files:

- `<id>_nir.tif` — Original NIR image (TIFF)
- `<id>_rgb.tif` — Original RGB image (TIFF)

### Example Structure

```text
.
├── 000000_nir.tif   # Original NIR
└── 000000_rgb.tif   # Original RGB
```

## Notes

- **Source state:** Files here are unaligned raw/extracted source images prior to RGB-to-NIR registration and mask alignment.
- **Downstream use:** Feed `<id>_nir.tif` and `<id>_rgb.tif` from this directory into the RGB-to-NIR alignment pipeline.

## Extracting Data

1. Extract or export the original NIR and RGB `.tif` pairs from the HSI-Road dataset into this folder.
2. Keep both `<id>` files paired before running alignment.
