# HSI-Road Relabelled: From Binary to Surface-Oriented Taxonomy

Official repository for the manuscript: **"[HSI-Road Relabelled: Surface-Aware Road-Scene Segmentation](https://doi.org/10.48550/arXiv.2609.12151)"**

[![Run In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imadalishah/HSI_Road_Relabeled/blob/main/notebook.ipynb) [![Run In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/notebook.ipynb)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Visitors](https://komarev.com/ghpvc/?username=imadalishah-HSI-Road-Relabeled&label=Views&color=blue)

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE.md)
[![Original Dataset](https://img.shields.io/badge/Original-HSI--Road-green.svg)](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road)
[![arXiv](https://img.shields.io/badge/arXiv-2609.12151-b31b1b.svg)](https://doi.org/10.48550/arXiv.2609.12151)
[![Annotations](https://img.shields.io/badge/Download-Relabelled%20Masks-orange.svg)](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/masks)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-blue.svg)](#acknowledgement)

> **Important:** Any use of this dataset, in any form, must adhere to the non-commercial and distribution license of the [original HSI-Road dataset](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road).
 
> ⚠️ **Repository status**
>
> **[03-Dec-2026] In Progress:** Direct Google Colab and Kaggle notebooks
>  
> **[02-Dec-2026] Release:** [Registration](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/registration) code and allied metadata
>
> **[01-Dec-2026] Release:** [Relabelled](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/masks/relabelledRGB) and [Aligned](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/masks/relabelledAligned) annotations, [Data-split](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/hsi_road_splits.json), and Codebase ([train.py](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/train.py))
>
> **[10-Sep-2026] Initial Commits:** Manuscript details and contribution

---

## Background

The Original HSI-Road dataset provides paired RGB and 25-channel NIR images with binary masks but no surface-level labels. This repository introduces a manually relabelled six-class taxonomy (**Background**, **Asphalt**, **Concrete**, **Dirt**, **Water**, and **Grass**) and an RGB-to-NIR registration pipeline with corresponding registered annotations.

Six semantic segmentation models are evaluated across four input modality configurations:
* **$\text{RGB}_{\text{ori}}$**: Original-resolution RGB.
* **$\text{RGB}_{\text{reg}}$**: Registered low-resolution RGB aligned with NIR space.
* **$\text{NIR}$**: 25-channel Near-Infrared images.
* **$\text{RGBN}_{\text{stk}}$**: Channel-stacked $\text{RGB}_{\text{reg}}$–NIR representation.

---

## Relabelled Six-Class Taxonomy

We refine the binary road masks into six detailed surface and off-road categories:

| Class ID | Class Name | Description & Scope |
| :---: | :--- | :--- |
| **0** | **Background** | Roadside structures, vegetation, pedestrians, and everything else not covered by the other classes |
| **1** | **Asphalt** | Paved asphalt roadways |
| **2** | **Concrete** | Concrete paths and road sections |
| **3** | **Dirt** | Unpaved dirt roads, soil tracks, and gravel paths |
| **4** | **Water** | Puddles, water bodies, and open drains/ditches |
| **5** | **Grass** | Roadside drivable grassy patches |

---
 
## Repository Structure
 
```text
HSI_Road_Relabeled/
├── images/
│   ├── original/             # Original RGB and NIR tif files
│   └── aligned/              # RGB-to-NIR aligned images
├── masks/
│   ├── relabelledRGB/        # Six-class masks for the original-resolution RGB images
│   └── relabelledAligned/    # Six-class masks registered to NIR space
├── registration/
│   ├── rgbNirAlignment.py    # RGB-to-NIR registration script
│   └── alignment_transforms.csv
├── hsi_road_splits.json      # Train/val/test split
├── train.py                  # Training and evaluation entry point
├── datasetConfig.py          # Dataset paths; edit to match your own storage
└── LICENSE.md
```
 
> The original RGB and NIR images are **not** distributed here. Download them from the [original HSI-Road repository](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road).

---

## Input Configurations

The evaluation pipeline tests [SMP library](https://github.com/qubvel-org/segmentation_models.pytorch) based models across 4 distinct input modality configurations to analyze multimodal surface perception:

<pre>
                ┌──► RGB<sub>ori</sub>    (Original High-Res RGB:       [3, 704, 1280])
                │
HSI-Road Pair ──┼──► RGB<sub>reg</sub>    (Registered Low-Res RGB:      [3, 192, 384])
                │
                ├──► NIR       (25-Channel Near-Infrared:    [25, 192, 384])
                │
                └──► RGBN<sub>stk</sub>   (Channel-stacked RGB<sub>reg</sub>+NIR:   [28, 192, 384])
</pre>

## Usage

### Setup
 
After downloading the original HSI-Road images, edit `datasetConfig.py` so the image, mask, and split paths match your own storage layout.
 
### Registering Original RGB to NIR Space
 
Register the RGB<sub>ori</sub> images to RGB<sub>reg</sub> using the provided alignment transforms:
 
```bash
python registration/rgbNirAlignment.py \
    --transforms registration/alignment_transforms.csv \
    --images-dir images/original \
    --rgb-output-dir images/aligned
```
 
| Argument | Description |
| :--- | :--- |
| `--transforms` | CSV file with the per-image alignment transforms |
| `--images-dir` | Directory containing the original HSI-Road images |
| `--rgb-output-dir` | Output directory for the registered RGB images |

### Training Segmentation Models

Train segmentation models across input modalities:

```bash
python train.py                                     # run everything
python train.py --architectures unet segformer      # train specific models
python train.py --modalities orig_NIR relabel_NIR   # train specific modalities
```

**Supported Architectures:**

| Value | Description |
| :--- | :--- |
| `unet` | U-Net with EfficientNet-B0 |
| `deeplabv3plus` | DeepLabV3+ with EfficientNet-B0 |
| `segformer` | SegFormer with MiT-B0 |
| `unet_cbam` | CBAM-augmented U-Net with EfficientNet-B0 |
| `upernettransformer` | UPerNet with MiT-B0 |
| `upernetcnn` | UPerNet with EfficientNet-B0 |

**Supported Modalities:**

| Value | Input Modality | Training Labels |
| :--- | :--- | :--- |
| `orig_RGB` | RGB<sub>ori</sub> | Original binary masks |
| `orig_NIR` | NIR | Original binary masks |
| `orig_relabel_RGB` | RGB<sub>ori</sub> | Relabelled six-class masks |
| `align_relabel_RGB` | RGB<sub>reg</sub> | Relabelled aligned masks |
| `relabel_NIR` | NIR | Relabelled aligned masks |
| `Fusion_OrigClasses` | RGBN<sub>stk</sub> | Original binary masks |
| `Fusion_Align_Rel` | RGBN<sub>stk</sub> | Relabelled aligned masks |

---

## License

* The **original raw RGB and 25-channel NIR images along with their masks** belong to the original [HSI-Road dataset](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road). Please adhere to their outlined license.
* The **6-class annotations (for original RGB and RGB+NIR aligned), registration pipeline, and allied code/data** in this repository are licensed under the [CC BY-NC 4.0](LICENSE.md).

---

## Acknowledgement

If you use this repository in your work, please acknowledge the relevant contributors:

For Six Class Annotation, registration pipeline or allied data:
```bibtex
@article{shah2026hsiroad6class,
  author    = {Shah, Imad Ali and Li, Jiarong and Glavin, Martin and Jones, Edward and Ward, Enda and Deegan, Brian},
  title     = {HSI-Road Relabeled: Surface-Aware Road-Scene Segmentation},
  journal   = {arXiv preprint arXiv:2609.12151},
  year      = {2026},
  doi       = {10.48550/arXiv.2609.12151},
  url       = {https://doi.org/10.48550/arXiv.2609.12151}
}

```

For Original HSI-Road Dataset:

```bibtex
@inproceedings{lu2020HSI,
  title     = {HSI Road: A Hyper Spectral Image Dataset for Road Segmentation},
  author    = {Jiarou Lu and Huafeng Liu and Yazhou Yao and Shuyin Tao and Zhenmin Tang and Jianfeng Lu},
  booktitle = {IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2020}
}

```

For SMP Library:

```bibtex
@misc{Iakubovskii:2019,
  Author = {Pavel Iakubovskii},
  Title = {Segmentation Models Pytorch},
  Year = {2019},
  Publisher = {GitHub},
  Journal = {GitHub repository},
  Howpublished = {\url{https://github.com/qubvel/segmentation_models.pytorch}}
}
```
