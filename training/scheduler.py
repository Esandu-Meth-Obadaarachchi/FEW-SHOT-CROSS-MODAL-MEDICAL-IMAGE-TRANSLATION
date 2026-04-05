# -*- coding: utf-8 -*-
"""
training/scheduler.py

Learning rate scheduler: warmup -> stable plateau -> linear decay.

Why warmup?
    AttentionGAN generators are more complex than standard ResNet generators
    (dual content + attention decoder branches). Starting with a small LR
    prevents early gradient explosions before the model stabilises.

Schedule shape (for total=3500, warmup=500):
    Iterations 0-500:   LR ramps linearly from 0 to full LR
    Iterations 500-2450: LR stays constant at full LR
    Iterations 2450-3500: LR decays linearly to 0

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch.optim as optim


def get_lr_scheduler(optimizer, warmup: int = 500, total: int = 3500):
    """
    Build a LambdaLR scheduler with warmup, plateau, and linear decay.

    Args:
        optimizer : torch Optimizer to wrap
        warmup    : Number of warmup iterations
        total     : Total training iterations

    Returns:
        torch.optim.lr_scheduler.LambdaLR instance
    """

    def lr_lambda(i: int) -> float:
        if i < warmup:
            return i / warmup                               # linear warmup
        elif i < total * 0.7:
            return 1.0                                      # stable plateau
        else:
            return max(0.0, 1.0 - (i - total * 0.7) / (total * 0.3))   # linear decay

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
