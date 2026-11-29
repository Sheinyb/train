# Image-Adaptive 3D LUT (classifier + 3 learned basis LUTs).
#
# Adapted from https://github.com/HuiZeng/Image-Adaptive-3DLUT (models.py)
# Copyright (c) Hui Zeng et al., licensed under the Apache License 2.0.
# Only the inference part is kept. The model was trained on the MIT-Adobe
# FiveK dataset to reproduce the retouching of a professional photographer.
import torch.nn as nn


def discriminator_block(in_filters, out_filters, normalization=False):
    layers = [nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
    if normalization:
        layers.append(nn.InstanceNorm2d(out_filters, affine=True))
    return layers


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Upsample(size=(256, 256), mode="bilinear"),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.InstanceNorm2d(16, affine=True),
            *discriminator_block(16, 32, normalization=True),
            *discriminator_block(32, 64, normalization=True),
            *discriminator_block(64, 128, normalization=True),
            *discriminator_block(128, 128),
            nn.Dropout(p=0.5),
            nn.Conv2d(128, 3, 8, padding=0),
        )

    def forward(self, x):
        return self.model(x)


class AdaptiveLUT(nn.Module):
    """Input: 1x3x256x256 sRGB thumbnail in [0,1].
    Output: 3x33x33x33 LUT, indexed [channel, b, g, r]."""

    def __init__(self, luts):
        super().__init__()
        self.classifier = Classifier()
        self.register_buffer("luts", luts)  # 3 x 3 x 33 x 33 x 33

    def forward(self, x):
        w = self.classifier(x).reshape(3, 1, 1, 1, 1)
        return (w * self.luts).sum(0)
