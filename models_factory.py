"""
models_factory.py

Creates segmentation models from SMP library for the passed architecture.
Except CBAM from custom file as CBAM has to be integrated in SC of UNet.
"""

import segmentation_models_pytorch as smp
from unet_cbam import UnetCBAM


# All SMP segmentation architectures
SMP_MODELS = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "manet": smp.MAnet,
    "linknet": smp.Linknet,
    "fpn": smp.FPN,
    "pspnet": smp.PSPNet,
    "pan": smp.PAN,
    "deeplabv3": smp.DeepLabV3,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "upernet": smp.UPerNet,
    "upernettransformer": smp.UPerNet,
    "upernetcnn": smp.UPerNet,
    "segformer": smp.Segformer,
}


def build_model(architecture, modality, num_classes):
    """
    Parameters
    ----------
    architecture : str
        One of:
        unet
        unet_cbam
        unetplusplus
        manet
        linknet
        fpn
        pspnet
        pan
        deeplabv3
        deeplabv3plus
        upernet
        segformer

    modality : ModalityConfig
        Contains:
            in_channels
            encoder_name

    num_classes : int
    """

    arch = architecture.lower()

    # Custom implementation
    if arch == "unet_cbam":
        return UnetCBAM(
            encoder_name=modality.get_encoder("unet"),
            encoder_weights=modality.encoder_weights,
            in_channels=modality.in_channels,
            classes=num_classes,
        )

    # SMP models
    if arch in SMP_MODELS:
        return SMP_MODELS[arch](
            encoder_name=modality.get_encoder(arch),
            encoder_weights=modality.encoder_weights,
            in_channels=modality.in_channels,
            classes=num_classes,
        )

    raise ValueError(
        f"Unknown architecture '{architecture}'. "
        f"Available architectures: {', '.join(['unet_cbam'] + sorted(SMP_MODELS.keys()))}"
    )
