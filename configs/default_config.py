# -*- coding: utf-8 -*-
"""
configs/default_config.py

All hyperparameters, paths, and training settings for
AttentionFOMAML_BrainCycleGAN (Model 5).

Edit only this file to change any setting.
Every other module imports from here.

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = './brainctmrdataset'
CT_DIR          = f'{BASE_DIR}/CT'
MRI_DIR         = f'{BASE_DIR}/MRI'
OUT_DIR         = f'{BASE_DIR}/AttentionFOMAML_Results'

# Validation / evaluation paths
CHECKPOINT_PATH = f'{OUT_DIR}/checkpoints/best_model.pth'
EVAL_OUTPUT_DIR = f'{BASE_DIR}/validation_results'

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

# ── Dataset ───────────────────────────────────────────────────────────────────
IMAGE_SIZE   = 256
TRAIN_RATIO  = 0.85    # 85 % train / 15 % validation split

# ── Model Architecture ────────────────────────────────────────────────────────
INPUT_NC  = 3          # Input channels  (RGB)
OUTPUT_NC = 3          # Output channels (RGB)
NGF       = 64         # Generator base filters
NDF       = 64         # Discriminator base filters
N_BLOCKS  = 9          # ResNet blocks inside AttentionGenerator

# ── Optimiser ─────────────────────────────────────────────────────────────────
LR_G    = 0.0002       # Generator learning rate
LR_D    = 0.00005      # Discriminator learning rate (lower = more stable)
BETA1   = 0.5          # Adam beta1

# ── Loss Weights ──────────────────────────────────────────────────────────────
# λ_cycle  — cycle consistency (anatomical round-trip anchor)
# λ_perc   — VGG perceptual    (high-level structural matching)
# λ_tissue — tissue loss       (GM / WM / CSF distribution)
# λ_edge   — edge loss         (anatomical boundary sharpness)
LAMBDA_CYCLE      = 5.0
LAMBDA_PERCEPTUAL = 0.2
LAMBDA_TISSUE     = 0.5
LAMBDA_EDGE       = 1.0

# ── FOMAML ────────────────────────────────────────────────────────────────────
INNER_LR    = 0.001    # SGD learning rate for inner-loop adaptation
INNER_STEPS = 5        # Number of inner-loop gradient steps per task

# ── Meta-Sampler ──────────────────────────────────────────────────────────────
K_SHOT      = 5        # Support set size  (few-shot: 5 examples)
QUERY_SIZE  = 10       # Query set size    (outer-loop evaluation)
NUM_TASKS   = 4        # Tasks sampled per meta-iteration

# ── Training Loop ─────────────────────────────────────────────────────────────
NUM_ITERS      = 3500  # Total meta-training iterations
VAL_INTERVAL   = 200   # Validate every N iterations
SAVE_INTERVAL  = 500   # Save checkpoint every N iterations
LR_WARMUP      = 500   # Warmup iterations for LR scheduler

# ── Early Stopping ────────────────────────────────────────────────────────────
ES_PATIENCE  = 6       # Stop if no SSIM improvement for this many checks
ES_MIN_DELTA = 0.002   # Minimum improvement to count as progress

# ── Validation ────────────────────────────────────────────────────────────────
VAL_NUM_SAMPLES       = 25    # Samples used during training-time validation
FINAL_VAL_NUM_SAMPLES = 50    # Samples used in final post-training validation
EVAL_BATCH_SIZE       = 1     # Batch size for standalone evaluation script

# ── Target Metric ─────────────────────────────────────────────────────────────
TARGET_SSIM = 0.82     # Research target: cycle SSIM >= 0.82
