
## Reproducing the registered RGB (RGB_reg)
 
The HSI-Road RGB images (3 × 704 × 1280) and NIR cubes (25 × 192 × 384) are **not pixel-aligned**.
We registered every RGB image onto the NIR grid once and release the **per-image transforms** in
`registration/alignment_transforms.csv`. The original HSI-Road images cannot be redistributed, so you
download them yourself and re-create the registered RGB locally with `rgbNirAlignment.py`. No
feature matching or optimisation is re-run, and the output is **identical, pixel for pixel**, to the
registered RGB used in the paper. All 6-class masks (at RGB resolution and registered to the NIR grid)
are already in this repository.
 
### 1. What you need
 
| Item | Source |
| :--- | :--- |
| Original RGB + NIR images (`images/{id}_rgb.tif`, `images/{id}_nir.tif`) | [HSI-Road](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road) |
| Per-image RGB→NIR transforms  | [alignment_transforms.csv](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/registration/alignment_transforms.csv) |
| Registration script  | [rgbNirAlignment.py](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/registration/rgbNirAlignment.py) |
 
Python ≥ 3.9 with:
 
```bash
pip install numpy opencv-python tifffile
```
 
### 2. Download HSI-Road
Follow original dataset guidelines: 
```bash
wget https://hsiroad-sh.oss-cn-shanghai.aliyuncs.com/hsi_road.tar.gz
tar -xvf hsi_road.tar.gz
```
 
You should then have `hsi_road/images/` holding `{id}_rgb.tif` and `{id}_nir.tif` (plus `{id}_vis.tif`,
which is not used), for 3,799 scenes with IDs `000000` to `003798`.
 
### 3. Create the registered RGB
 
Run from the repository root:
 
```bash
python registration/rgbNirAlignment.py \
    --transforms      registration/alignment_transforms.csv \
    --images-dir      hsi_road/images \
    --rgb-output-dir  data/images/aligned
```
 
| Output | Shape / type | Content |
| :--- | :--- | :--- |
| `data/images/aligned/{id}_rgb.tif` | 192 × 384 × 3, `uint8` (H × W × C) | **RGB_reg**: RGB registered to the NIR grid |
 
Each RGB image is resized to 384 × 192 (bicubic), then warped with its stored 2 × 3 affine (bicubic,
reflected border). The registered masks in `annotations/relabelledAligned/` were made with the **same**
affine (nearest-neighbour interpolation, so label values are never blended), so they line up with this output.
 
Useful options:
 
| Option | Purpose |
| :--- | :--- |
| `--ids 000000 000001 ...` | Process selected scenes only (IDs, or a text file with one ID per line) |
| `--checkerboard-dir data/checkerboard` | Save RGB/NIR checkerboard overlays for a visual check |
| `--reference-rgb <dir>` | Compare the output pixel by pixel with an our existing registered RGB (for our use only) |
 
