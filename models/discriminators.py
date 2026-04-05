# -*- coding: utf-8 -*-
"""
models/discriminators.py

PatchGAN Discriminator for Model 5.

Receives only the IMAGE tensor (B, 3, H, W).
Attention maps from AttentionGenerator are NOT passed here.

Reference: Isola et al., "pix2pix" (CVPR 2017)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch.nn as nn


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator with a 70x70 receptive field.

    Instead of classifying the whole image as real or fake,
    PatchGAN classifies overlapping 70x70 patches. This encourages
    the generator to produce realistic LOCAL texture — important
    for brain tissue patterns where fine structure matters.

    Output shape: (B, 1, 16, 16) — one prediction per patch.

    Note: Receives only the image tensor (B, 3, H, W).
    Attention maps from AttentionGenerator are never passed here.
    """

    def __init__(self, input_nc=3, ndf=64):
        super().__init__()

        def block(in_ch, out_ch, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(input_nc, ndf,      norm=False),   # 256 -> 128
            *block(ndf,      ndf * 2),                # 128 -> 64
            *block(ndf * 2,  ndf * 4),                # 64  -> 32
            *block(ndf * 4,  ndf * 8),                # 32  -> 16
            nn.Conv2d(ndf * 8, 1, 4, padding=1)       # 16  -> 16 (patch predictions)
        )

    def forward(self, x):
        return self.model(x)
