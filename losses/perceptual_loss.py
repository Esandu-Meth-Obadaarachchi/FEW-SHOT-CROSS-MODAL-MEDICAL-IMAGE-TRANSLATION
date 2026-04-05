# -*- coding: utf-8 -*-
"""
losses/perceptual_loss.py

Perceptual Loss using a pre-trained VGG16 feature extractor.

Brain MRI has rich spatial structure — sulci, gyri, ventricles —
that pixel-wise L1/L2 loss cannot evaluate. Perceptual loss compares
what a pre-trained VGG16 "sees" (mid-level features) rather than
comparing raw pixel values.

Layer used: block3_conv3 (index 16 in VGG16 features).
These features encode textures and intermediate shape patterns,
which are highly relevant for brain anatomy preservation.

Critical preprocessing:
    Images in this model:  [-1, 1]
    VGG16 expects:         [0, 255] minus ImageNet channel means

Reference: Johnson et al., "Perceptual Losses for Real-Time Style
Transfer and Super-Resolution" (ECCV 2016)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch
import torch.nn as nn
from torchvision.models import vgg16
from configs.default_config import DEVICE


class PerceptualLoss(nn.Module):
    """
    VGG16-based perceptual loss.

    Compares feature maps at block3_conv3 between real and generated
    images. A lower perceptual loss means the generated image preserves
    more of the high-level structural information present in the target.
    """

    def __init__(self):
        super().__init__()

        vgg = vgg16(pretrained=True).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False

        # Extract up to block3_conv3 (layer index 16)
        self.extractor = nn.Sequential(*list(vgg.children())[:16]).to(DEVICE)

        # ImageNet channel means (RGB order) for preprocessing
        self.register_buffer(
            'mean',
            torch.tensor([123.68, 116.779, 103.939]).view(1, 3, 1, 1)
        )
        self.l1 = nn.L1Loss()

    def _preprocess(self, x):
        """Convert [-1, 1] to VGG format: [0, 255] minus ImageNet mean."""
        x = (x + 1.0) / 2.0 * 255.0
        return torch.clamp(x - self.mean, -255.0, 255.0)

    def forward(self, real, fake):
        """
        Args:
            real: Real image tensor (B, 3, H, W) in [-1, 1]
            fake: Generated image tensor (B, 3, H, W) in [-1, 1]
        Returns:
            Scalar perceptual loss, clamped to [0, 100]
        """
        real_feats = self.extractor(self._preprocess(real))
        fake_feats = self.extractor(self._preprocess(fake))
        return torch.clamp(self.l1(fake_feats, real_feats), 0.0, 100.0)
