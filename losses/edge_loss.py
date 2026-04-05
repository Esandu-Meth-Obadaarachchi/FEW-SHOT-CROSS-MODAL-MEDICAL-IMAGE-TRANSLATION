# -*- coding: utf-8 -*-
"""
losses/edge_loss.py

Edge Preservation Loss (Sobel-based) — Brain-specific Loss #3.

Brain MRI has clinically critical sharp boundaries:
    - Skull / cortex interface
    - Gray matter / white matter transition
    - Ventricle walls

Sobel operator computes horizontal and vertical intensity gradients.
Edge magnitude = sqrt(Gx^2 + Gy^2).
Loss = L1 between real and fake edge magnitude maps.

Epsilon inside sqrt prevents NaN in flat (zero-gradient) regions.

Reference: Abu-Srhan et al., "Paired-unpaired Unsupervised Attention
Guided GAN with transfer learning for bidirectional brain MR-CT
synthesis" (2021)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgePreservationLoss(nn.Module):
    """
    Sobel-based edge preservation loss.

    Converts both real and generated images to grayscale, then applies
    Sobel filtering to get edge magnitude maps. The L1 distance between
    these maps penalises the generator for blurring anatomical boundaries.
    """

    def __init__(self):
        super().__init__()

        sobel_x = torch.tensor([[-1., 0., 1.],
                                  [-2., 0., 2.],
                                  [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.],
                                  [ 0.,  0.,  0.],
                                  [ 1.,  2.,  1.]]).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        self.l1 = nn.L1Loss()

    def _edges(self, img):
        """
        Compute Sobel edge magnitude.

        Args:
            img: (B, 3, H, W) in [-1, 1]
        Returns:
            edge_mag: (B, 1, H, W) — gradient magnitude
        """
        gray = (0.299 * img[:, 0:1] +
                0.587 * img[:, 1:2] +
                0.114 * img[:, 2:3])
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)   # eps prevents NaN

    def forward(self, real_img, fake_img):
        """
        Args:
            real_img: Real image in [-1, 1]
            fake_img: Generated image in [-1, 1]
        Returns:
            Edge L1 loss (scalar), clamped to [0, 10]
        """
        return torch.clamp(
            self.l1(self._edges(fake_img), self._edges(real_img)),
            0.0, 10.0
        )
