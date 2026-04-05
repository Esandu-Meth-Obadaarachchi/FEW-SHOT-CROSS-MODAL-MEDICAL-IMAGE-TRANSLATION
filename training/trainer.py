# -*- coding: utf-8 -*-
"""
training/trainer.py

Main meta-training loop for AttentionFOMAML_BrainCycleGAN.

Progress print monitors all 5 loss components every 50 iterations:
    G_adv    -> adversarial signal (is the generator fooling the discriminator?)
    G_cycle  -> cycle consistency  (anatomical round-trip fidelity)
    G_perc   -> perceptual         (VGG feature-space structural quality)
    G_tissue -> tissue distribution (GM / WM / CSF correctness)
    G_edge   -> edge sharpness     (anatomical boundary fidelity)
    D_avg    -> discriminator health (target: ~0.5 = balanced)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import gc
import torch

from data.sampler import MetaBrainSampler
from evaluation.validator import validate
from training.early_stopping import EarlyStopping
from training.scheduler import get_lr_scheduler
from utils.logger import Logger
from configs.default_config import (
    K_SHOT, QUERY_SIZE, NUM_TASKS,
    NUM_ITERS, VAL_INTERVAL, SAVE_INTERVAL, LR_WARMUP,
    ES_PATIENCE, ES_MIN_DELTA,
    VAL_NUM_SAMPLES, FINAL_VAL_NUM_SAMPLES,
    TARGET_SSIM,
)


def clear_memory():
    """Free GPU memory cache between heavy operations."""
    gc.collect()
    torch.cuda.empty_cache()


def train(
    model,
    train_dataset,
    val_dataset,
    out_dir,
    num_iters=NUM_ITERS,
    k_shot=K_SHOT,
    query_size=QUERY_SIZE,
    num_tasks=NUM_TASKS,
    val_interval=VAL_INTERVAL,
    save_interval=SAVE_INTERVAL,
):
    """
    Run the full meta-training loop.

    Args:
        model         : AttentionFOMAML_BrainCycleGAN instance
        train_dataset : Training dataset (BrainCTMRIDataset or Subset)
        val_dataset   : Validation dataset
        out_dir       : Root output directory for checkpoints, images, logs
        num_iters     : Total meta-training iterations
        k_shot        : Support set size (few-shot)
        query_size    : Query set size
        num_tasks     : Tasks per meta-iteration
        val_interval  : Validate every N iterations
        save_interval : Save periodic checkpoint every N iterations
    """
    sampler = MetaBrainSampler(train_dataset, k_shot, query_size, num_tasks)
    logger  = Logger(out_dir)
    stopper = EarlyStopping(
        patience=ES_PATIENCE,
        min_delta=ES_MIN_DELTA,
        save_dir=f"{out_dir}/checkpoints"
    )

    sch_G     = get_lr_scheduler(model.opt_G,     warmup=LR_WARMUP, total=num_iters)
    sch_D_CT  = get_lr_scheduler(model.opt_D_CT,  warmup=LR_WARMUP, total=num_iters)
    sch_D_MRI = get_lr_scheduler(model.opt_D_MRI, warmup=LR_WARMUP, total=num_iters)

    print(f"\nTraining AttentionFOMAML_BrainCycleGAN for {num_iters} iterations")
    print(f"  Attention: ON  |  FOMAML: ON  |  Brain losses: tissue / edge / perceptual")
    print(f"  Validate every {val_interval} iters  |  Checkpoint every {save_interval} iters\n")

    for it in range(num_iters):
        meta_batch = sampler.sample_meta_batch()
        losses     = model.meta_train_step(meta_batch)
        logger.log_train(losses)

        sch_G.step()
        sch_D_CT.step()
        sch_D_MRI.step()

        # Progress print every 50 iterations
        if (it + 1) % 50 == 0:
            d_avg = (losses.get('D_CT', 0) + losses.get('D_MRI', 0)) / 2
            if d_avg < 0.3:
                d_health = "too strong"
            elif d_avg > 0.7:
                d_health = "too weak"
            else:
                d_health = "balanced"

            print(
                f"[{it+1:4d}/{num_iters}] "
                f"G={losses.get('G_total', 0):.3f} "
                f"cyc={losses.get('G_cycle', 0):.3f} "
                f"tissue={losses.get('G_tissue', 0):.3f} "
                f"edge={losses.get('G_edge', 0):.3f} "
                f"perc={losses.get('G_perc', 0):.3f} | "
                f"D={d_avg:.3f} ({d_health}) | "
                f"lr={sch_G.get_last_lr()[0]:.5f}"
            )

        # Validation
        if (it + 1) % val_interval == 0:
            print(f"\n{'='*70}")
            print(f"VALIDATION — Iteration {it + 1}")
            print(f"{'='*70}")

            metrics = validate(model, val_dataset, num_samples=VAL_NUM_SAMPLES)
            logger.log_val(metrics)

            print(f"  Cycle SSIM  (primary):      {metrics['cycle_ssim']:.4f}")
            print(f"  Approx SSIM (unpaired ref): {metrics['approx_ssim']:.4f}")

            if metrics['cycle_ssim'] >= TARGET_SSIM:
                print(f"  TARGET REACHED! Cycle SSIM >= {TARGET_SSIM}")
            elif metrics['cycle_ssim'] >= 0.80:
                print("  Excellent! Very close to target.")
            elif metrics['cycle_ssim'] >= 0.60:
                print("  Good progress. Keep going.")
            else:
                print("  Still learning. Check loss curves.")

            logger.save_samples(model, val_dataset, it + 1)
            logger.plot_curves(it + 1)
            logger.save_json()

            if stopper(metrics['cycle_ssim'], model):
                print(f"\nEarly stopping at iteration {it + 1}")
                break

            print(f"{'='*70}\n")

        # Periodic checkpoint
        if (it + 1) % save_interval == 0:
            ckpt_path = f"{out_dir}/checkpoints/iter_{it+1}.pth"
            torch.save({
                'iteration':  it,
                'G_CT2MRI':   model.G_CT2MRI.state_dict(),
                'G_MRI2CT':   model.G_MRI2CT.state_dict(),
                'D_CT':       model.D_CT.state_dict(),
                'D_MRI':      model.D_MRI.state_dict(),
                'model_name': 'AttentionFOMAML_BrainCycleGAN',
            }, ckpt_path)
            print(f"Checkpoint saved: {ckpt_path}")
            clear_memory()

    # Final evaluation after training completes (or early stop)
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    final = validate(model, val_dataset, num_samples=FINAL_VAL_NUM_SAMPLES)
    print(f"\n  Final Cycle SSIM:  {final['cycle_ssim']:.4f}")
    print(f"  Final Approx SSIM: {final['approx_ssim']:.4f}")
    print(f"  Best Cycle SSIM:   {stopper.best:.4f}")
    print(f"  Results saved to:  {out_dir}")

    logger.log_val(final)
    logger.plot_curves(num_iters)
    logger.save_json()
