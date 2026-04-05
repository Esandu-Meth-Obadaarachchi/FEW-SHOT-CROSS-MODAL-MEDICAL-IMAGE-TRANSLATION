# -*- coding: utf-8 -*-
"""
utils/checkpoint.py

Checkpoint save and load utilities.

Checkpoint format (.pth):
    {
        'G_CT2MRI':   state_dict,
        'G_MRI2CT':   state_dict,
        'D_CT':       state_dict,
        'D_MRI':      state_dict,
        'iteration':  int,
        'best_ssim':  float,
        'model_name': str,
    }

Both generators are AttentionGenerator — their state_dicts include
the dual-branch (content + attention) decoder weights.

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import torch
from configs.default_config import DEVICE


def save_checkpoint(model, out_path: str, iteration: int = 0,
                    best_ssim: float = 0.0):
    """
    Save all four networks to a single .pth checkpoint file.

    Args:
        model     : AttentionFOMAML_BrainCycleGAN instance
        out_path  : Full file path including .pth extension
        iteration : Current training iteration (for logging)
        best_ssim : Best cycle SSIM seen so far
    """
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save({
        'G_CT2MRI':   model.G_CT2MRI.state_dict(),
        'G_MRI2CT':   model.G_MRI2CT.state_dict(),
        'D_CT':       model.D_CT.state_dict(),
        'D_MRI':      model.D_MRI.state_dict(),
        'iteration':  iteration,
        'best_ssim':  best_ssim,
        'model_name': 'AttentionFOMAML_BrainCycleGAN',
    }, out_path)
    print(f"Checkpoint saved: {out_path}")


def load_checkpoint(checkpoint_path: str, model):
    """
    Load a saved checkpoint into an existing AttentionFOMAML_BrainCycleGAN.

    Args:
        checkpoint_path: Path to .pth file
        model          : AttentionFOMAML_BrainCycleGAN instance to update in-place

    Returns:
        The same model with weights loaded (in-place update)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)

    model.G_CT2MRI.load_state_dict(ckpt['G_CT2MRI'])
    model.G_MRI2CT.load_state_dict(ckpt['G_MRI2CT'])
    model.D_CT.load_state_dict(ckpt['D_CT'])
    model.D_MRI.load_state_dict(ckpt['D_MRI'])

    best_ssim = ckpt.get('best_ssim', 'unknown')
    iteration = ckpt.get('iteration', 'unknown')

    print(f"Checkpoint loaded: {checkpoint_path}")
    print(f"  Iteration: {iteration}  |  Best SSIM: {best_ssim}")

    return model
