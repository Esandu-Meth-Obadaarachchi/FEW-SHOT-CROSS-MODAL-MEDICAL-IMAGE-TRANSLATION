# -*- coding: utf-8 -*-
"""
train.py

Main training entry point for AttentionFOMAML_BrainCycleGAN (Model 5).

Usage on VastAI / any Linux server:
    python train.py

Data expected at:
    ./brainctmrdataset/CT/    <- brain CT scans (.png / .jpg)
    ./brainctmrdataset/MRI/   <- brain MRI scans (.png / .jpg)

To change paths, hyperparameters, or training settings, edit:
    configs/default_config.py

References:
    - Tang et al.,  "AttentionGAN" (TNNLS 2021)
    - Finn et al.,  "MAML" (ICML 2017)
    - Nichol et al., "Reptile / FOMAML" (2018)
    - Zhu et al.,   "CycleGAN" (ICCV 2017)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import random
import numpy as np
import torch

from configs.default_config import (
    SEED, CT_DIR, MRI_DIR, OUT_DIR,
    LR_G, LR_D, BETA1,
    LAMBDA_CYCLE, LAMBDA_PERCEPTUAL, LAMBDA_TISSUE, LAMBDA_EDGE,
    INNER_LR, INNER_STEPS,
    NUM_ITERS, K_SHOT, QUERY_SIZE, NUM_TASKS,
    VAL_INTERVAL, SAVE_INTERVAL,
    TRAIN_RATIO,
)
from data.dataset import BrainCTMRIDataset, get_transform
from training.model import AttentionFOMAML_BrainCycleGAN
from training.trainer import train
from utils.visualize import visualise_attention


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def main():
    set_seed(SEED)

    # ── Sanity check data directories ─────────────────────────────────────────
    for d in [CT_DIR, MRI_DIR]:
        if not os.path.exists(d):
            print(f"ERROR: Directory not found: {d}")
            print("Check CT_DIR and MRI_DIR in configs/default_config.py")
            return
        n = len([f for f in os.listdir(d)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"Found {n} images in: {d}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    train_transform = get_transform(augment=True)
    val_transform   = get_transform(augment=False)

    # Build full dataset with training transforms, then split
    full_ds = BrainCTMRIDataset(CT_DIR, MRI_DIR, transform=train_transform)

    n_train   = int(TRAIN_RATIO * len(full_ds))
    n_val     = len(full_ds) - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    print(f"Train: {len(train_ds)} samples  |  Val: {len(val_ds)} samples")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AttentionFOMAML_BrainCycleGAN(
        lr_G=LR_G,
        lr_D=LR_D,
        beta1=BETA1,
        lambda_cycle=LAMBDA_CYCLE,
        lambda_perceptual=LAMBDA_PERCEPTUAL,
        lambda_tissue=LAMBDA_TISSUE,
        lambda_edge=LAMBDA_EDGE,
        inner_lr=INNER_LR,
        inner_steps=INNER_STEPS,
    )

    print("\nExpected SSIM progression:")
    print("  Iter  500:  ~0.45-0.55  (attention layers stabilising)")
    print("  Iter 1500:  ~0.60-0.72")
    print("  Iter 3000:  ~0.75-0.87  (brain + attention synergy)")
    print(f"  Target:     >0.82\n")

    # ── Train ─────────────────────────────────────────────────────────────────
    train(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        out_dir=OUT_DIR,
        num_iters=NUM_ITERS,
        k_shot=K_SHOT,
        query_size=QUERY_SIZE,
        num_tasks=NUM_TASKS,
        val_interval=VAL_INTERVAL,
        save_interval=SAVE_INTERVAL,
    )

    # ── Post-training: attention visualisation ─────────────────────────────────
    print("\nGenerating attention visualisations...")
    visualise_attention(
        model, val_ds,
        num_samples=6,
        out_dir=f"{OUT_DIR}/attention_maps"
    )

    print(f"\nAll done! Results in: {OUT_DIR}")


if __name__ == '__main__':
    main()
