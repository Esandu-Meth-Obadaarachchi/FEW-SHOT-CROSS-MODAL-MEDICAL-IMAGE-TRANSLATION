# -*- coding: utf-8 -*-
"""
utils/visualize.py

Attention map visualisation for qualitative analysis.

For each sample, produces a 6-panel figure:
    Real CT | Fake MRI | Mean Attention | Attn Map 1 | Attn Map 2 | Attn Map 3

The mean attention heatmap shows WHERE the generator focuses most when
translating CT -> MRI. In a well-trained model you should see:
    - High attention on brain tissue regions (not skull / background)
    - Lower attention on uniform background areas
    - Focused attention on ventricles and sulci

This is a key qualitative contribution for thesis Chapter 4 (Results).

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from configs.default_config import DEVICE


def visualise_attention(model, val_dataset, num_samples: int = 4,
                         out_dir: str = './attention_vis'):
    """
    Generate and save attention visualisation figures.

    Args:
        model       : AttentionFOMAML_BrainCycleGAN instance
        val_dataset : Validation dataset (BrainCTMRIDataset or Subset)
        num_samples : Number of samples to visualise
        out_dir     : Directory to save figures
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval_mode()

    indices = random.sample(range(len(val_dataset)), min(num_samples, len(val_dataset)))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            batch   = val_dataset[idx]
            real_CT = batch['ct'].unsqueeze(0).to(DEVICE)

            # AttentionGenerator returns (image, attn_maps)
            fake_MRI, attn = model.G_CT2MRI(real_CT)

            attn_np   = attn[0].cpu().numpy()       # (10, H, W)
            mean_attn = attn_np.mean(axis=0)        # (H, W)

            def denorm(t):
                img = t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                return np.clip(img * 0.5 + 0.5, 0, 1)

            fig, axes = plt.subplots(1, 6, figsize=(24, 4))

            axes[0].imshow(denorm(real_CT),  cmap='gray')
            axes[0].set_title('Real CT')

            axes[1].imshow(denorm(fake_MRI), cmap='gray')
            axes[1].set_title('Fake MRI')

            axes[2].imshow(mean_attn, cmap='hot')
            axes[2].set_title('Mean Attention\n(10 maps averaged)')

            for j in range(3):
                axes[3 + j].imshow(attn_np[j], cmap='hot')
                axes[3 + j].set_title(f'Attn Map {j + 1}')

            for ax in axes:
                ax.axis('off')

            plt.suptitle(f'CT->MRI Attention — Sample {i + 1}', fontsize=11)
            plt.tight_layout()

            save_path = os.path.join(out_dir, f'attn_sample_{i+1:03d}.png')
            plt.savefig(save_path, dpi=120)
            plt.close()

            print(f"  Saved: {save_path}")

    model.train_mode()
    print(f"Attention visualisation complete: {num_samples} samples -> {out_dir}/")
