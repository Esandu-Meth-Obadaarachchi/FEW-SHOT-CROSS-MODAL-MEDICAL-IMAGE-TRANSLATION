# -*- coding: utf-8 -*-
"""
losses/tissue_loss.py

Tissue Segmentation Loss for brain MRI — Brain-specific Loss #1.

CT and MRI encode brain tissue at entirely different intensity ranges.
This loss explicitly enforces that the synthesised MRI has the same
tissue-class spatial distribution as a real MRI.

Four tissue classes (calibrated for normalised [-1, 1] images):
    Class 0: Background   (intensity < -0.6)
    Class 1: CSF          (-0.6 to -0.2)   -> ventricles, sulci
    Class 2: Gray Matter  (-0.2 to  0.3)   -> cortex
    Class 3: White Matter (>= 0.3)         -> deep brain structures

Loss = soft cross-entropy between real and fake tissue probability maps.
Analogy: a radiologist checking that GM / WM / CSF are in the right place.

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TissueSegmentationLoss(nn.Module):
    """
    Brain tissue segmentation loss.

    Segments both real and generated images into 4 tissue classes using
    intensity thresholds on a grayscale projection. Then computes a soft
    cross-entropy between the two tissue maps to penalise mis-placed tissue.
    """

    def __init__(self):
        super().__init__()

    def _segment(self, img):
        """
        Segment brain tissues via intensity thresholds.

        Args:
            img: (B, 3, H, W) in [-1, 1]
        Returns:
            one_hot: (B, 4, H, W) — soft tissue probability map
        """
        gray = (0.299 * img[:, 0:1] +
                0.587 * img[:, 1:2] +
                0.114 * img[:, 2:3])   # (B, 1, H, W)

        B, _, H, W = gray.shape
        g = gray[:, 0]                 # (B, H, W)

        mask = torch.zeros(B, H, W, dtype=torch.long, device=img.device)
        mask[g < -0.6]                     = 0   # Background
        mask[(g >= -0.6) & (g < -0.2)]     = 1   # CSF
        mask[(g >= -0.2) & (g <  0.3)]     = 2   # Gray Matter
        mask[g >= 0.3]                      = 3   # White Matter

        # One-hot: (B, H, W) -> (B, 4, H, W)
        one_hot = F.one_hot(mask, num_classes=4).permute(0, 3, 1, 2).float()
        return one_hot

    def forward(self, real_img, fake_img):
        """
        Args:
            real_img: Real image in [-1, 1]
            fake_img: Generated image in [-1, 1]
        Returns:
            Tissue cross-entropy loss (scalar), clamped to [0, 10]
        """
        real_tissues = self._segment(real_img)
        fake_tissues = self._segment(fake_img)
        eps = 1e-7
        fake_tissues = torch.clamp(fake_tissues, eps, 1.0 - eps)
        loss = -torch.sum(real_tissues * torch.log(fake_tissues + eps))
        loss = loss / real_tissues.numel()
        return torch.clamp(loss, 0.0, 10.0)
