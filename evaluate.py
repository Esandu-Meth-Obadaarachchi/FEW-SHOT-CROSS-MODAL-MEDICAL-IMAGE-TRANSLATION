# -*- coding: utf-8 -*-
"""
evaluate.py

Standalone evaluation script — run after training is complete.

Usage:
    python evaluate.py

    or with custom paths:
    python evaluate.py --checkpoint ./path/to/best_model.pth \
                       --data_dir   ./brainctmrdataset       \
                       --output_dir ./validation_results

What this does:
    1. Loads the best checkpoint saved during training
    2. Evaluates on the training set (to check memorisation)
    3. Evaluates on the validation set (to check generalisation)
    4. Computes and prints train vs val SSIM / PSNR / MSE / MAE gaps
    5. Gives an overfitting verdict
    6. Saves 10 visual sample grids to output_dir/validation_samples/
    7. Writes a text report to output_dir/validation_results.txt

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import argparse
from pathlib import Path

from configs.default_config import CHECKPOINT_PATH, BASE_DIR, EVAL_OUTPUT_DIR
from evaluation.overfitting_test import run_complete_validation


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate AttentionFOMAML_BrainCycleGAN'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=CHECKPOINT_PATH,
        help='Path to best_model.pth checkpoint'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=BASE_DIR,
        help='Base dataset directory containing CT/ and MRI/ subdirectories'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=EVAL_OUTPUT_DIR,
        help='Directory to save validation results and sample images'
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    run_complete_validation(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
