# -*- coding: utf-8 -*-
"""
utils/logger.py

Logger — tracks losses, generates training curves, saves sample grids.

Tracks:
    Training losses: G_total, G_adv, G_cycle, G_perc, G_tissue, G_edge
                     D_CT, D_MRI
    Validation:      cycle_ssim, approx_ssim

Outputs per validation interval:
    images/iter_XXXXX.png  — 6-panel sample grid (CT, fake MRI, recon CT,
                             real MRI, fake CT, attention heatmap)
    training_curves.png    — generator / discriminator / SSIM curves
    logs/log.json          — all metrics as JSON for offline analysis

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch

from configs.default_config import DEVICE, TARGET_SSIM


class Logger:
    """
    Training logger with curve plotting and sample grid generation.
    """

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.train   = defaultdict(list)
        self.val     = defaultdict(list)

        os.makedirs(f"{out_dir}/images",      exist_ok=True)
        os.makedirs(f"{out_dir}/checkpoints", exist_ok=True)
        os.makedirs(f"{out_dir}/logs",        exist_ok=True)
        os.makedirs(f"{out_dir}/attention",   exist_ok=True)

    def log_train(self, losses: dict):
        """Append one iteration's loss values."""
        for k, v in losses.items():
            self.train[k].append(float(v))

    def log_val(self, metrics: dict):
        """Append one validation round's metric values."""
        for k, v in metrics.items():
            self.val[k].append(float(v))

    def save_samples(self, model, val_dataset, iteration: int):
        """
        Save a 6-panel image grid.

        Panels: Real CT | Fake MRI | Recon CT | Real MRI | Fake CT | Attn Map

        The attention map (rightmost panel) shows what the CT->MRI generator
        focuses on — high values = regions the model is most translating.
        In a well-trained model you should see focus on brain tissue, not skull.
        """
        batch    = val_dataset[0]
        real_CT  = batch['ct'].unsqueeze(0).to(DEVICE)
        real_MRI = batch['mri'].unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            fake_MRI, attn_CT2MRI = model.G_CT2MRI(real_CT)
            recon_CT, _           = model.G_MRI2CT(fake_MRI)
            fake_CT,  _           = model.G_MRI2CT(real_MRI)

        def denorm(t):
            img = t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            return np.clip(img * 0.5 + 0.5, 0, 1)

        attn_vis = attn_CT2MRI[0].mean(dim=0).cpu().numpy()   # (H, W) mean heatmap

        fig, axes = plt.subplots(1, 6, figsize=(24, 4))
        panels = [
            (denorm(real_CT),  'Real CT',            'gray'),
            (denorm(fake_MRI), 'Fake MRI (CT->MRI)', 'gray'),
            (denorm(recon_CT), 'Recon CT',           'gray'),
            (denorm(real_MRI), 'Real MRI',           'gray'),
            (denorm(fake_CT),  'Fake CT (MRI->CT)',  'gray'),
        ]

        for ax, (img, title, cmap) in zip(axes[:5], panels):
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.axis('off')

        axes[5].imshow(attn_vis, cmap='hot')
        axes[5].set_title('CT->MRI Attention\n(mean of 10 maps)', fontsize=9)
        axes[5].axis('off')

        plt.suptitle(f'Attention-FOMAML-Brain CycleGAN — Iter {iteration}', fontsize=11)
        plt.tight_layout()
        path = f"{self.out_dir}/images/iter_{iteration:05d}.png"
        plt.savefig(path, dpi=120)
        plt.close()

    def plot_curves(self, iteration: int):
        """Plot generator losses, discriminator losses, and validation SSIM."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Generator losses
        if self.train.get('G_total'):
            axes[0].plot(self.train['G_total'],  label='G_total',  linewidth=2)
            axes[0].plot(self.train['G_cycle'],  label='G_cycle',  linewidth=1.5)
            axes[0].plot(self.train['G_adv'],    label='G_adv',    linewidth=1.5)
        if self.train.get('G_tissue'):
            axes[0].plot(self.train['G_tissue'], label='G_tissue', linewidth=1.5, linestyle='--')
        if self.train.get('G_edge'):
            axes[0].plot(self.train['G_edge'],   label='G_edge',   linewidth=1.5, linestyle='--')
        if self.train.get('G_perc'):
            axes[0].plot(self.train['G_perc'],   label='G_perc',   linewidth=1.5, linestyle='--')
        axes[0].set_title('Generator Losses (-- = brain-specific)')
        axes[0].legend(fontsize=8)
        axes[0].grid(True)

        # Discriminator losses
        if self.train.get('D_CT'):
            axes[1].plot(self.train['D_CT'],  label='D_CT',  color='red')
            axes[1].plot(self.train['D_MRI'], label='D_MRI', color='blue')
            axes[1].axhline(0.5, color='gray', linestyle='--', label='Target ~0.5')
        axes[1].set_title('Discriminator Losses (target: ~0.5)')
        axes[1].legend()
        axes[1].grid(True)

        # Validation SSIM
        if self.val.get('cycle_ssim'):
            axes[2].plot(self.val['cycle_ssim'],  label='Cycle SSIM',
                         color='green', marker='o')
            axes[2].plot(self.val['approx_ssim'], label='Approx SSIM (biased)',
                         color='orange', marker='s', alpha=0.6)
            axes[2].axhline(TARGET_SSIM, color='red', linestyle='--',
                            label=f'Target {TARGET_SSIM}')
            axes[2].set_ylim([0, 1])
        axes[2].set_title('Validation SSIM')
        axes[2].legend()
        axes[2].grid(True)

        plt.suptitle(f'Attention-FOMAML-Brain CycleGAN (iter {iteration})', fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{self.out_dir}/training_curves.png", dpi=120)
        plt.close()

    def save_json(self):
        """Export all metrics to JSON for offline analysis."""
        data = {
            'train': {k: [float(x) for x in v] for k, v in self.train.items()},
            'val':   {k: [float(x) for x in v] for k, v in self.val.items()},
        }
        with open(f"{self.out_dir}/logs/log.json", 'w') as f:
            json.dump(data, f, indent=2)
