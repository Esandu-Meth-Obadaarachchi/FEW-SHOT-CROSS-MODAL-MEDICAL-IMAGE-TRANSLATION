# -*- coding: utf-8 -*-
"""
training/early_stopping.py

Early stopping monitor based on cycle SSIM.

Stops training if cycle SSIM does not improve by at least min_delta
for `patience` consecutive validation checks. Automatically saves the
best model checkpoint to disk whenever a new best is found.

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import numpy as np
import torch


class EarlyStopping:
    """
    Monitor cycle SSIM and stop training if no improvement is seen.

    Usage:
        stopper = EarlyStopping(patience=6, min_delta=0.002, save_dir='...')
        if stopper(current_ssim, model):
            break  # stop training
    """

    def __init__(self, patience=6, min_delta=0.002, save_dir='./checkpoints'):
        """
        Args:
            patience : Number of validation checks without improvement before stopping
            min_delta: Minimum change in SSIM to count as an improvement
            save_dir : Directory to write best_model.pth
        """
        self.patience  = patience
        self.min_delta = min_delta
        self.save_dir  = save_dir
        self.best      = -np.inf
        self.counter   = 0
        self.stop      = False
        os.makedirs(save_dir, exist_ok=True)
        print(f"EarlyStopping: patience={patience}, min_delta={min_delta}")

    def __call__(self, ssim_val: float, model) -> bool:
        """
        Check SSIM and decide whether to stop.

        Args:
            ssim_val: Current cycle SSIM from validation
            model   : AttentionFOMAML_BrainCycleGAN instance

        Returns:
            True if training should stop, False otherwise
        """
        if ssim_val > self.best + self.min_delta:
            print(f"  SSIM improved: {self.best:.4f} -> {ssim_val:.4f}")
            self.best    = ssim_val
            self.counter = 0

            torch.save({
                'G_CT2MRI':   model.G_CT2MRI.state_dict(),
                'G_MRI2CT':   model.G_MRI2CT.state_dict(),
                'D_CT':       model.D_CT.state_dict(),
                'D_MRI':      model.D_MRI.state_dict(),
                'best_ssim':  self.best,
                'model_name': 'AttentionFOMAML_BrainCycleGAN'
            }, os.path.join(self.save_dir, 'best_model.pth'))

            print(f"  Best model saved (cycle SSIM = {self.best:.4f})")
        else:
            self.counter += 1
            print(f"  No improvement. Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                print(f"\nEarly stop triggered at cycle_ssim={self.best:.4f}")
                self.stop = True

        return self.stop
