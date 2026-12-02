# HSI-Road Relabelled: From Binary to Surface-Oriented Taxonomy

Official repository for the manuscript: **"[HSI-Road Relabelled: Surface-Aware Road-Scene Segmentation](https://doi.org/10.48550/arXiv.2609.12151)"**

**Important**: Usage of the dataset (in any form or shape) must adhere to the [original HSI-Road](https://github.com/NUST-Machine-Intelligence-Laboratory/hsi_road) non-commercial and distribution license.

> ⚠️ **Repository Status:**
>
> **[02-Dec-2026] Release:** [Registration](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/registration) code and allied metadata
>
> **[01-Dec-2026] Release:** [Relabelled](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/masks/relabelledRGB) and [Aligned](https://github.com/imadalishah/HSI_Road_Relabeled/tree/main/masks/relabelledAligned) annotations, [Data-split](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/hsi_road_splits.json), and Codebase ([train.py](https://github.com/imadalishah/HSI_Road_Relabeled/blob/main/train.py))
>
> **[10-Sep-2026] Initial Commits:** Manuscript details and contribution

---

## Abstract

The Original HSI-Road dataset provides paired RGB and 25-channel NIR images with binary masks but no surface-level labels. This repository introduces a manually relabelled six-class taxonomy (**Background**, **Asphalt**, **Concrete**, **Dirt**, **Water**, and **Grass**) and an RGB-to-NIR registration pipeline with corresponding registered annotations.

Six semantic segmentation models are evaluated across four input modal configurations:
* **$\text{RGB}_{\text{ori}}$**: Original-resolution RGB.
* **$\text{RGB}_{\text{reg}}$**: Registered low-resolution RGB aligned with NIR space.
* **$\text{NIR}$**: 25-channel Near-Infrared images.
* **$\text{RGBN}_{\text{stk}}$**: Channel-stacked $\text{RGB}_{\text{reg}}$–NIR representation.

The benchmark quantifies the combined effect of registration and spatial-resolution reduction on RGB, along with evaluating NIR and $\text{RGBN}_{\text{stk}}$ configurations using per-class/mean IoU and F1 scores.

---

## Relabelled Six-Class Taxonomy

We refine the binary road masks into six detailed surface and off-road categories:

| Class ID | Class Name | Description & Scope |
| :---: | :--- | :--- |
| **0** | **Background** | Roadside structures, vegetation, pedestrians, and everything else not covered by the other classes |
| **1** | **Asphalt** | Paved asphalt roadways |
| **2** | **Concrete** | Concrete paths and road sections |
| **3** | **Dirt** | Unpaved dirt roads, soil tracks, and gravel paths |
| **4** | **Water** | Puddles, water bodies, and open drain/ditches |
| **5** | **Grass** | Road side drivable grassy patches |

---

## Input Configurations

The evaluation pipeline tests [SMP library](https://github.com/qubvel-org/segmentation_models.pytorch) based models across 4 distinct input modality configurations to analyze multimodal surface perception:

```text
                ┌──► RGB_ori  (Original High-Res RGB:       [3, 704, 1280])
                │
HSI-Road Pair ──┼──► RGB_reg  (Registered Low-Res RGB:      [3, 192, 384])
                │
                ├──► NIR      (25-Channel Near-Infrared:    [25, 192, 384])
                │
                └──► RGBN_stk (Channel-stacked RGB_reg+NIR: [28, 192, 384])
```

## Usage
 
### Original RGB to Co-Registered RGB Processing
 
Register the original RGB images to NIR space using the provided alignment transforms:
 
```bash
python registration/rgbNirAlignment.py \
    --transforms      registration/alignment_transforms.csv \
    --images-dir images/original \
    --rgb-output-dir images/aligned
```
 
| Argument | Description |
| :--- | :--- |
| `--transforms` | CSV file with the per-image alignment transforms |
| `--images-dir` | Directory containing the original HSI-Road images |
| `--rgb-output-dir` | Output directory for the registered RGB images |

 ### Training Segmentation Models

Run semantic segmentation model training across input modalities:

```bash
python train.py                                    # run everything
python train.py --modalities orig_NIR relabel_NIR  # Example: specific modalities training
python train.py --architectures unet segformer     # Example: specific models training
python train.py --dry-run                          # sanity-check data loading only

```

| Option / Argument | Description |
| --- | --- |
| `--modalities` | Select specific input modalities to train (default: all) |
| `--architectures` | Select specific model architectures to train (default: all) |
| `--dry-run` | Sanity-check data loading only without running training |

**Supported Architectures:**

| Option / Argument | Description |
| --- | --- |
| `unet` | U-Net with EfficientNet-B0 |
| `deeplabv3plus` | DeepLabV3+ with EfficientNet-B0 |
| `segformer` | SegFormer with MiT-B0 |
| `unet_cbam` | CBAM augmented U-Net with EfficientNet-B0 |
| `upernettransformer` | UPerNet with MiT-B0 |
| `upernetcnn` | UPerNet with EfficientNet-B0 |

**Supported Modalities:**

* `orig_RGB`
* `orig_NIR`
* `orig_relabel_RGB`
* `align_relabel_RGB`
* `relabel_NIR`
* `Fusion_OrigClasses`
* `Fusion_Align_Rel`

---

### Key Relabelled Dataset Findings

* **$\text{RGB}_{\text{ori}}$** achieves the highest overall performance across models and Class wise metrics.
* **$\text{RGBN}_{\text{stk}}$** consistently improves over both single-modal **$\text{RGB}_{\text{reg}}$** and **$\text{NIR}$** for 5 out of 6 evaluated models.
* **Water** shows the most significant, consistent class-level gain under $\text{RGBN}_{\text{stk}}$, while **Grass** segmentation performance remains heavily configuration-dependent.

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
