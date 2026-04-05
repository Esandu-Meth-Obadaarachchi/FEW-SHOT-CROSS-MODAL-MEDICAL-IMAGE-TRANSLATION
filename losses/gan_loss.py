# -*- coding: utf-8 -*-
"""
losses/gan_loss.py

Least-Squares GAN (LSGAN) adversarial loss.

More stable than vanilla BCE because it penalises the generator for
producing images that are "far" from real in the discriminator output
space, rather than just wrong in direction. This reduces mode collapse
and training instability — important for medical image synthesis.

Reference: Mao et al., "LSGAN" (ICCV 2017)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch
import torch.nn as nn


class LSGANLoss(nn.Module):
    """
    Least-Squares GAN loss.

    Real target = 1.0
    Fake target = 0.0

    Loss = MSE(prediction, target)
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, is_real: bool):
        """
        Args:
            pred    : discriminator output tensor
            is_real : True  -> target = ones (real label)
                      False -> target = zeros (fake label)
        Returns:
            scalar loss
        """
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.mse(pred, target)
