# config.py

from datasetConfig import datasetConfig
from dataclasses import dataclass


ARCHITECTURES = ["unet", "deeplabv3plus", "segformer", "unet_cbam", "upernettransformer", "upernetcnn"]
# ARCHITECTURES = ["upernettransformer", "upernetcnn"]
MODALITIES_LIST = [
    "orig_RGB",
    "orig_NIR",

    "orig_relabel_RGB",
    "align_relabel_RGB",
    "relabel_NIR",

    "Fusion_OrigClasses",
    "Fusion_Align_Rel"
    ]

# orig_NIR align_relabel_RGB relabel_NIR Fusion_OrigClasses Fusion_Align_Rel

CLASS_NAMES_BY_NUM_CLASSES = {
    6: ["Non-Driv.", "Asphalt", "Concrete", "Dirt", "Water", "Grassy"],
    2: ["Non-Driv.", "Road"],
}

# Hex colors per label_no, for the 6-class relabelled masks.
CLASS_COLORS_BY_NUM_CLASSES = {
    6: ["#3D7D37", "#804080", "#B0B0B0", "#8B4513", "#5CADFF", "#7CDF7C"],
    2: ["#3D7D37", "#804080",]
}

def _hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)  # cv2 uses BGR

@dataclass
class ModalityConfig:
    image_dir: str
    mask_dir: str
    image_suffix: str
    mask_suffix: str
    rgb_channels: int
    native_size: tuple
    out_classes: int

    # only used for RGB+NIR fusion
    nir_dir: str = None
    nir_suffix: str = None
    nir_channels: int = 0

    encoder_name: str = None
    encoder_weights: str = None # we can use "imagenet" for rgb only

    @property
    def in_channels(self):
        return self.rgb_channels + self.nir_channels

    @property
    def class_names(self):
        return CLASS_NAMES_BY_NUM_CLASSES.get(
            self.out_classes,
            [f"class_{i}" for i in range(self.out_classes)],
        )

    @property
    def class_colors(self):
        """List of BGR tuples (for cv2), one per label_no, or None if no
        fixed colormap is defined for this many classes (predict_and_save
        will fall back to an auto-generated colormap)."""
        hex_colors = CLASS_COLORS_BY_NUM_CLASSES.get(self.out_classes)
        if hex_colors is None:
            return None
        return [_hex_to_bgr(c) for c in hex_colors]

    def get_encoder(self, architecture):
        """
        Select encoder depending on architecture.
        """
        architecture = architecture.lower()

        if architecture in ("segformer", "upernettransformer"):
            return "mit_b0"
        return "efficientnet-b0"




MODALITIES = {
    "orig_RGB": ModalityConfig(
        image_dir=datasetConfig["orig_RGB"]["image_path"],
        image_suffix=datasetConfig["orig_RGB"]["image_suffix"],
        mask_dir=datasetConfig["orig_RGB"]["mask_path"],
        mask_suffix=datasetConfig["orig_RGB"]["mask_suffix"],
        rgb_channels=datasetConfig["orig_RGB"]["channels"],
        native_size=datasetConfig["orig_RGB"]["resolution"],
        out_classes=datasetConfig["orig_RGB"]["out_classes"],
    ),

    "orig_NIR": ModalityConfig(
        image_dir=datasetConfig["orig_NIR"]["image_path"],
        image_suffix=datasetConfig["orig_NIR"]["image_suffix"],
        mask_dir=datasetConfig["orig_NIR"]["mask_path"],
        mask_suffix=datasetConfig["orig_NIR"]["mask_suffix"],
        rgb_channels=datasetConfig["orig_NIR"]["channels"],
        native_size=datasetConfig["orig_NIR"]["resolution"],
        out_classes=datasetConfig["orig_NIR"]["out_classes"],
    ),

    "orig_relabel_RGB": ModalityConfig(
        image_dir=datasetConfig["orig_relabel_RGB"]["image_path"],
        image_suffix=datasetConfig["orig_relabel_RGB"]["image_suffix"],
        mask_dir=datasetConfig["orig_relabel_RGB"]["mask_path"],
        mask_suffix=datasetConfig["orig_relabel_RGB"]["mask_suffix"],
        rgb_channels=datasetConfig["orig_relabel_RGB"]["channels"],
        native_size=datasetConfig["orig_relabel_RGB"]["resolution"],
        out_classes=datasetConfig["orig_relabel_RGB"]["out_classes"],
    ),

    "align_relabel_RGB": ModalityConfig(
        image_dir=datasetConfig["align_relabel_RGB"]["image_path"],
        image_suffix=datasetConfig["align_relabel_RGB"]["image_suffix"],
        mask_dir=datasetConfig["align_relabel_RGB"]["mask_path"],
        mask_suffix=datasetConfig["align_relabel_RGB"]["mask_suffix"],
        rgb_channels=datasetConfig["align_relabel_RGB"]["channels"],
        native_size=datasetConfig["align_relabel_RGB"]["resolution"],
        out_classes=datasetConfig["align_relabel_RGB"]["out_classes"],
    ),

    "relabel_NIR": ModalityConfig(
        image_dir=datasetConfig["relabel_NIR"]["image_path"],
        image_suffix=datasetConfig["relabel_NIR"]["image_suffix"],
        mask_dir=datasetConfig["relabel_NIR"]["mask_path"],
        mask_suffix=datasetConfig["relabel_NIR"]["mask_suffix"],
        rgb_channels=datasetConfig["relabel_NIR"]["channels"],
        native_size=datasetConfig["relabel_NIR"]["resolution"],
        out_classes=datasetConfig["relabel_NIR"]["out_classes"],
    ),

    "Fusion_OrigClasses": ModalityConfig(
        image_dir=datasetConfig["Fusion_OrigClasses"]["image_path"],       # aligned RGB
        image_suffix=datasetConfig["Fusion_OrigClasses"]["image_suffix"],
        nir_dir=datasetConfig["Fusion_OrigClasses"]["nir_path"],           # orig NIR
        nir_suffix=datasetConfig["Fusion_OrigClasses"]["nir_suffix"],
        mask_dir=datasetConfig["Fusion_OrigClasses"]["mask_path"],
        mask_suffix=datasetConfig["Fusion_OrigClasses"]["mask_suffix"],
        rgb_channels=datasetConfig["Fusion_OrigClasses"]["rgb_channels"],
        nir_channels=datasetConfig["Fusion_OrigClasses"]["nir_channels"],
        native_size=datasetConfig["Fusion_OrigClasses"]["resolution"],
        out_classes=datasetConfig["Fusion_OrigClasses"]["out_classes"],
    ),

    "Fusion_Align_Rel": ModalityConfig(
        image_dir=datasetConfig["Fusion_Align_Rel"]["image_path"],         # aligned RGB
        image_suffix=datasetConfig["Fusion_Align_Rel"]["image_suffix"],
        nir_dir=datasetConfig["Fusion_Align_Rel"]["nir_path"],             # orig NIR
        nir_suffix=datasetConfig["Fusion_Align_Rel"]["nir_suffix"],
        mask_dir=datasetConfig["Fusion_Align_Rel"]["mask_path"],
        mask_suffix=datasetConfig["Fusion_Align_Rel"]["mask_suffix"],
        rgb_channels=datasetConfig["Fusion_Align_Rel"]["rgb_channels"],
        nir_channels=datasetConfig["Fusion_Align_Rel"]["nir_channels"],
        native_size=datasetConfig["Fusion_Align_Rel"]["resolution"],
        out_classes=datasetConfig["Fusion_Align_Rel"]["out_classes"],
    ),
}

class HP:
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 300
    SEED = 42
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    DEVICE = "cuda"
    USE_AMP = True
    EARLY_STOPPING = True
    ES_PATIENCE = 50

    OUTPUT_DIR = f"./experiments/{SEED}"
    SPLITS_FILE = "./hsi_road_splits.json"