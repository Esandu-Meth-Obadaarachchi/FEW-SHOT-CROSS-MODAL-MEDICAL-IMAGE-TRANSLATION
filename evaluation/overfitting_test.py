# -*- coding: utf-8 -*-
"""
evaluation/overfitting_test.py

Standalone overfitting analysis: compares train-set vs val-set metrics.

This script:
    1. Loads a saved checkpoint
    2. Runs full validation on the training set
    3. Runs full validation on the validation set
    4. Computes train-val gaps for SSIM, PSNR, MSE, MAE
    5. Prints an overfitting verdict
    6. Saves visual sample outputs

Overfitting thresholds (SSIM gap = train_ssim - val_ssim):
    < 0.05  -> No overfitting (good generalisation)
    0.05-0.10 -> Mild overfitting (acceptable for research)
    > 0.10  -> Significant overfitting

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset
from skimage.metrics import structural_similarity as calculate_ssim
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import mean_squared_error as calculate_mse

from configs.default_config import DEVICE, EVAL_BATCH_SIZE
from models.generators import AttentionGenerator


# ─── Metric calculation ────────────────────────────────────────────────────────

def _calculate_metrics(real_img, generated_img, reconstructed_img):
    """
    Compute cycle metrics for a single image.

    Args:
        real_img         : (B, 3, 256, 256) original CT
        generated_img    : (B, 3, 256, 256) generated MRI
        reconstructed_img: (B, 3, 256, 256) reconstructed CT

    Returns:
        dict with cycle_ssim, cycle_psnr, cycle_mse, cycle_mae
    """
    real_np  = ((real_img[0].cpu().permute(1, 2, 0).numpy() + 1) / 2)
    recon_np = ((reconstructed_img[0].cpu().permute(1, 2, 0).numpy() + 1) / 2)

    cycle_ssim = calculate_ssim(real_np, recon_np,
                                 data_range=1.0, channel_axis=2)
    cycle_psnr = calculate_psnr(real_np, recon_np, data_range=1.0)
    cycle_mse  = calculate_mse(real_np, recon_np)
    cycle_mae  = float(np.mean(np.abs(real_np - recon_np)))

    return {
        'cycle_ssim': cycle_ssim,
        'cycle_psnr': cycle_psnr,
        'cycle_mse':  cycle_mse,
        'cycle_mae':  cycle_mae,
    }


# ─── Dataset-level validation ──────────────────────────────────────────────────

def validate_on_dataset(G_CT2MRI, G_MRI2CT, dataloader,
                         dataset_name: str = "Validation") -> dict:
    """
    Run full validation on a dataloader.

    Args:
        G_CT2MRI    : CT -> MRI generator (AttentionGenerator — simple forward, no tuple)
        G_MRI2CT    : MRI -> CT generator
        dataloader  : DataLoader to iterate over
        dataset_name: Label for logging

    Returns:
        dict with mean and std for cycle_ssim, cycle_psnr, cycle_mse, cycle_mae
    """
    G_CT2MRI.eval()
    G_MRI2CT.eval()

    all_ssim = []
    all_psnr = []
    all_mse  = []
    all_mae  = []

    print(f"\nRunning validation on {dataset_name} set...")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Validating {dataset_name}"):
            # Support both key conventions ('ct'/'mri' and 'CT'/'MRI')
            real_CT  = batch.get('ct', batch.get('CT')).to(DEVICE)
            real_MRI = batch.get('mri', batch.get('MRI')).to(DEVICE)

            # AttentionGenerator in evaluate.py version returns single tensor
            # (no gradient checkpointing); handle both tuple and tensor outputs
            out_ct2mri = G_CT2MRI(real_CT)
            fake_MRI   = out_ct2mri[0] if isinstance(out_ct2mri, tuple) else out_ct2mri

            out_mri2ct = G_MRI2CT(fake_MRI)
            recon_CT   = out_mri2ct[0] if isinstance(out_mri2ct, tuple) else out_mri2ct

            out_fake_ct = G_MRI2CT(real_MRI)
            fake_CT     = out_fake_ct[0] if isinstance(out_fake_ct, tuple) else out_fake_ct

            metrics = _calculate_metrics(real_CT, fake_MRI, recon_CT)
            all_ssim.append(metrics['cycle_ssim'])
            all_psnr.append(metrics['cycle_psnr'])
            all_mse.append(metrics['cycle_mse'])
            all_mae.append(metrics['cycle_mae'])

    G_CT2MRI.train()
    G_MRI2CT.train()

    return {
        'cycle_ssim':     float(np.mean(all_ssim)),
        'cycle_ssim_std': float(np.std(all_ssim)),
        'cycle_psnr':     float(np.mean(all_psnr)),
        'cycle_psnr_std': float(np.std(all_psnr)),
        'cycle_mse':      float(np.mean(all_mse)),
        'cycle_mse_std':  float(np.std(all_mse)),
        'cycle_mae':      float(np.mean(all_mae)),
        'cycle_mae_std':  float(np.std(all_mae)),
        'num_samples':    len(all_ssim),
    }


# ─── Sample visualisation ──────────────────────────────────────────────────────

def visualize_samples(G_CT2MRI, G_MRI2CT, dataloader,
                       num_samples: int = 10, save_dir: str = './validation_samples'):
    """
    Generate and save sample output grids (2 rows x 3 columns).

    Row 1: Real CT | Generated MRI | Reconstructed CT
    Row 2: Real MRI | Generated CT | Reconstructed MRI
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    G_CT2MRI.eval()
    G_MRI2CT.eval()

    print(f"\nGenerating {num_samples} sample outputs...")

    def to_display(tensor):
        img = tensor[0].cpu().permute(1, 2, 0).numpy()
        return np.clip((img + 1) / 2, 0, 1)

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_samples:
                break

            real_CT  = batch.get('ct', batch.get('CT')).to(DEVICE)
            real_MRI = batch.get('mri', batch.get('MRI')).to(DEVICE)

            out = G_CT2MRI(real_CT)
            fake_MRI = out[0] if isinstance(out, tuple) else out

            out = G_MRI2CT(real_MRI)
            fake_CT = out[0] if isinstance(out, tuple) else out

            out = G_MRI2CT(fake_MRI)
            recon_CT = out[0] if isinstance(out, tuple) else out

            out = G_CT2MRI(fake_CT)
            recon_MRI = out[0] if isinstance(out, tuple) else out

            fig, axes = plt.subplots(2, 3, figsize=(15, 10))

            axes[0, 0].imshow(to_display(real_CT));  axes[0, 0].set_title('Real CT')
            axes[0, 1].imshow(to_display(fake_MRI)); axes[0, 1].set_title('Generated MRI')
            axes[0, 2].imshow(to_display(recon_CT)); axes[0, 2].set_title('Reconstructed CT')
            axes[1, 0].imshow(to_display(real_MRI)); axes[1, 0].set_title('Real MRI')
            axes[1, 1].imshow(to_display(fake_CT));  axes[1, 1].set_title('Generated CT')
            axes[1, 2].imshow(to_display(recon_MRI));axes[1, 2].set_title('Reconstructed MRI')

            for ax in axes.flat:
                ax.axis('off')

            plt.tight_layout()
            plt.savefig(f'{save_dir}/sample_{i+1:03d}.png', dpi=150, bbox_inches='tight')
            plt.close()

    G_CT2MRI.train()
    G_MRI2CT.train()
    print(f"Samples saved to {save_dir}/")


# ─── Main validation entry point ──────────────────────────────────────────────

def run_complete_validation(checkpoint_path: str, data_dir: str, output_dir: str):
    """
    Load a checkpoint and run train-vs-val overfitting analysis.

    Args:
        checkpoint_path: Path to best_model.pth
        data_dir       : Base directory containing CT/ and MRI/ folders
        output_dir     : Directory to write results and sample images
    """
    from data.dataset import BrainCTMRIDataset, get_transform

    print("\n" + "=" * 80)
    print("LOADING MODEL AND DATA")
    print("=" * 80)

    ct_dir  = os.path.join(data_dir, 'CT')
    mri_dir = os.path.join(data_dir, 'MRI')

    transform    = get_transform(augment=False)
    full_dataset = BrainCTMRIDataset(ct_dir, mri_dir, transform)

    total_size  = len(full_dataset)
    train_size  = int(0.85 * total_size)
    indices     = list(range(total_size))
    np.random.seed(42)
    np.random.shuffle(indices)

    train_dataset = Subset(full_dataset, indices[:train_size])
    val_dataset   = Subset(full_dataset, indices[train_size:])

    print(f"Total: {total_size} | Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    val_loader   = DataLoader(val_dataset,   batch_size=EVAL_BATCH_SIZE, shuffle=False)

    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt      = torch.load(checkpoint_path, map_location=DEVICE)
    G_CT2MRI  = AttentionGenerator().to(DEVICE)
    G_MRI2CT  = AttentionGenerator().to(DEVICE)
    G_CT2MRI.load_state_dict(ckpt['G_CT2MRI'])
    G_MRI2CT.load_state_dict(ckpt['G_MRI2CT'])
    print("Model loaded successfully!")

    if 'iteration' in ckpt:
        print(f"  Checkpoint iteration: {ckpt['iteration']}")
    if 'best_ssim' in ckpt:
        print(f"  Checkpoint best SSIM: {ckpt['best_ssim']:.4f}")

    # Validate
    train_results = validate_on_dataset(G_CT2MRI, G_MRI2CT, train_loader, "Training")
    val_results   = validate_on_dataset(G_CT2MRI, G_MRI2CT, val_loader,   "Validation")

    # Print results
    print("\n" + "=" * 80)
    print("VALIDATION RESULTS")
    print("=" * 80)

    for label, res in [("TRAINING", train_results), ("VALIDATION", val_results)]:
        print(f"\n{label} SET ({res['num_samples']} samples):")
        print(f"  Cycle SSIM: {res['cycle_ssim']:.4f} +/- {res['cycle_ssim_std']:.4f}")
        print(f"  Cycle PSNR: {res['cycle_psnr']:.2f} +/- {res['cycle_psnr_std']:.2f} dB")
        print(f"  Cycle MSE:  {res['cycle_mse']:.6f} +/- {res['cycle_mse_std']:.6f}")
        print(f"  Cycle MAE:  {res['cycle_mae']:.4f} +/- {res['cycle_mae_std']:.4f}")

    # Overfitting analysis
    ssim_gap = train_results['cycle_ssim'] - val_results['cycle_ssim']
    psnr_gap = train_results['cycle_psnr'] - val_results['cycle_psnr']
    mse_gap  = val_results['cycle_mse']   - train_results['cycle_mse']

    print("\n" + "=" * 80)
    print("OVERFITTING ANALYSIS")
    print("=" * 80)
    print(f"\nTrain-Val Gaps:")
    print(f"  SSIM gap: {ssim_gap:.4f}  (train - val)")
    print(f"  PSNR gap: {psnr_gap:.2f} dB")
    print(f"  MSE gap:  {mse_gap:.6f}  (val - train)")

    print(f"\nOverfitting Assessment:")
    if abs(ssim_gap) < 0.05:
        verdict = "NO OVERFITTING DETECTED"
        print(f"  {verdict}")
        print(f"  SSIM gap ({abs(ssim_gap):.4f}) < 0.05 threshold")
        print("  Model generalises well to unseen data")
    elif abs(ssim_gap) < 0.10:
        verdict = "MILD OVERFITTING"
        print(f"  {verdict}")
        print(f"  SSIM gap ({abs(ssim_gap):.4f}) between 0.05 and 0.10")
        print("  Acceptable for research purposes")
    else:
        verdict = "SIGNIFICANT OVERFITTING"
        print(f"  {verdict}")
        print(f"  SSIM gap ({abs(ssim_gap):.4f}) > 0.10 threshold")

    if ssim_gap < 0:
        print("\n  Note: Validation performance BETTER than training.")
        print("  This can happen due to meta-learning generalisation effect")
        print("  or statistical variation in the small validation set.")

    # Save samples
    visualize_samples(
        G_CT2MRI, G_MRI2CT, val_loader,
        num_samples=10,
        save_dir=os.path.join(output_dir, 'validation_samples')
    )

    # Write results to file
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, 'validation_results.txt')

    with open(results_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ATTENTION-FOMAML-BRAIN CYCLEGAN — VALIDATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Checkpoint: {checkpoint_path}\n\n")

        for label, res in [("TRAINING", train_results), ("VALIDATION", val_results)]:
            f.write(f"{label} SET:\n")
            f.write(f"  Samples:    {res['num_samples']}\n")
            f.write(f"  Cycle SSIM: {res['cycle_ssim']:.4f} +/- {res['cycle_ssim_std']:.4f}\n")
            f.write(f"  Cycle PSNR: {res['cycle_psnr']:.2f} +/- {res['cycle_psnr_std']:.2f} dB\n")
            f.write(f"  Cycle MSE:  {res['cycle_mse']:.6f} +/- {res['cycle_mse_std']:.6f}\n")
            f.write(f"  Cycle MAE:  {res['cycle_mae']:.4f} +/- {res['cycle_mae_std']:.4f}\n\n")

        f.write("OVERFITTING ANALYSIS:\n")
        f.write(f"  SSIM gap: {ssim_gap:.4f}\n")
        f.write(f"  PSNR gap: {psnr_gap:.2f} dB\n")
        f.write(f"  MSE gap:  {mse_gap:.6f}\n")
        f.write(f"  Verdict:  {verdict}\n")

    print(f"\nResults saved to: {results_file}")
    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)
