import segmentation_models_pytorch as smp

import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        # Avoid reduction below 1 channel
        reduced_planes = max(1, in_planes // ratio)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, reduced_planes, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_planes, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_map = torch.cat([avg_out, max_out], dim=1)
        spatial_map = self.conv1(spatial_map)
        return x * self.sigmoid(spatial_map)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x
class UnetCBAM(nn.Module):
    def __init__(
        self,
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=25,  # Match your HSI channels
        classes=5,       # Match your HSI-Road classes
        **kwargs
    ):
        super().__init__()
        # 1. Initialize the base SMP UNet
        self.base_model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            **kwargs
        )

        # 2. Extract channel depths for each encoder stage
        encoder_out_channels = self.base_model.encoder.out_channels

        # 3. Instantiate CBAM blocks for each skip connection level
        self.cbam_blocks = nn.ModuleList()

        for i, ch in enumerate(encoder_out_channels):
            if i == len(encoder_out_channels) - 1:
                self.cbam_blocks.append(nn.Identity())   # bottleneck
            else:
                self.cbam_blocks.append(CBAM(ch))

    def forward(self, x):
        # Extract features from SMP encoder
        features = self.base_model.encoder(x)

        # Apply CBAM to each feature scale (excluding the bottleneck)
        cbam_features = [
            block(feat)
            for block, feat in zip(self.cbam_blocks, features)
        ]

        # Pass refined features to decoder & segmentation head
        decoder_output = self.base_model.decoder(cbam_features)
        masks = self.base_model.segmentation_head(decoder_output)

        return masks