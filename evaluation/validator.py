# -*- coding: utf-8 -*-
"""
evaluation/validator.py

Validation function used during training.

Primary metric: Cycle SSIM
    CT -> fake_MRI -> recon_CT
    SSIM(real_CT, recon_CT) measures how well the model preserves CT
    anatomy through the full translation cycle.

Secondary metric: Approx SSIM(fake_MRI, real_MRI)
    Biased because data is unpaired, but gives a rough quality reference.

Note on generator calls:
    model.G_CT2MRI is an AttentionGenerator — returns a tuple.
    Always unpack as: image, _ = model.G_CT2MRI(input)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import random
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_metric

from configs.default_config import DEVICE


def validate(model, val_dataset, num_samples: int = 25) -> dict:
    """
    Compute cycle SSIM and approximate SSIM on a random subset of val_dataset.

    Args:
        model       : AttentionFOMAML_BrainCycleGAN instance
        val_dataset : Validation dataset (BrainCTMRIDataset or Subset)
        num_samples : Number of samples to evaluate

    Returns:
        dict with keys:
            'cycle_ssim'  — mean cycle SSIM (primary metric)
            'approx_ssim' — mean approx SSIM (secondary / biased)
    """
    model.eval_mode()

    cycle_ssim_list  = []
    approx_ssim_list = []

    indices = random.sample(
        range(len(val_dataset)),
        min(num_samples, len(val_dataset))
    )

    with torch.no_grad():
        for idx in indices:
            batch    = val_dataset[idx]
            real_CT  = batch['ct'].unsqueeze(0).to(DEVICE)
            real_MRI = batch['mri'].unsqueeze(0).to(DEVICE)

            # Unpack tuple from AttentionGenerator
            fake_MRI, _ = model.G_CT2MRI(real_CT)
            recon_CT, _ = model.G_MRI2CT(fake_MRI)
            fake_CT_,  _ = model.G_MRI2CT(real_MRI)

            def to_np(t):
                img = t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                return np.clip(img * 0.5 + 0.5, 0, 1)

            real_CT_np  = to_np(real_CT)
            recon_CT_np = to_np(recon_CT)
            real_MRI_np = to_np(real_MRI)
            fake_MRI_np = to_np(fake_MRI)

            cycle_ssim  = ssim_metric(real_CT_np,  recon_CT_np,
                                      data_range=1.0, channel_axis=2)
            approx_ssim = ssim_metric(real_MRI_np, fake_MRI_np,
                                      data_range=1.0, channel_axis=2)

            cycle_ssim_list.append(cycle_ssim)
            approx_ssim_list.append(approx_ssim)

    model.train_mode()

    return {
        'cycle_ssim':  float(np.mean(cycle_ssim_list)),
        'approx_ssim': float(np.mean(approx_ssim_list)),
    }
