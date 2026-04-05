# -*- coding: utf-8 -*-
"""
training/model.py

AttentionFOMAML_BrainCycleGAN — the core Model 5 class.

This is the novel contribution of the thesis. It integrates:
    - AttentionGAN generator (Tang et al., TNNLS 2021)
    - First-Order MAML (Finn et al., ICML 2017 / Nichol et al., 2018)
    - Three brain-specific losses: tissue, perceptual, edge

What makes it novel over prior work:
    Model 1 (Base CycleGAN):     ResNet generator, standard losses
    Model 2 (Neuro-Guided):      + 3 brain-specific losses
    Model 4 (FOMAML-CycleGAN):  + first-order meta-learning
    Model 5 (THIS):              + AttentionGAN + FOMAML + 3 brain losses

Tuple handling — IMPORTANT:
    AttentionGenerator.forward() always returns (image, attn_maps).
    The private helper _gen(G, x) unpacks this cleanly everywhere.
    Only the image tensor is passed to discriminators and cycle losses.
    Attention maps are returned from generate() for visualisation.

FOMAML inner loop:
    Uses cycle + tissue loss (lightweight, stable for 5-shot adaptation).
    Perceptual and edge losses are omitted in the inner loop — they are
    too expensive and can destabilise fast adaptation with only 5 examples.

FOMAML outer loop:
    All 5 losses applied on the query set using the ADAPTED generators.
    Gradients from the adapted model are transferred to the ORIGINAL
    model (the first-order MAML trick — no second-order Hessian needed).

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import copy
import itertools
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from configs.default_config import DEVICE
from models.generators import AttentionGenerator
from models.discriminators import Discriminator
from losses.gan_loss import LSGANLoss
from losses.perceptual_loss import PerceptualLoss
from losses.tissue_loss import TissueSegmentationLoss
from losses.edge_loss import EdgePreservationLoss


class AttentionFOMAML_BrainCycleGAN:
    """
    Full Model 5: Attention + FOMAML + Brain-Specific CycleGAN.

    Default hyperparameters (calibrated for stability and performance):
        lambda_cycle      = 5.0   (cycle consistency anchor)
        lambda_perceptual = 0.2   (VGG perceptual — keep small relative scale)
        lambda_tissue     = 0.5   (GM / WM / CSF distribution)
        lambda_edge       = 1.0   (anatomical boundary sharpness)
        inner_lr          = 0.001 (SGD inner loop — conservative)
        inner_steps       = 5     (balance adaptation vs stability)
    """

    def __init__(
        self,
        lr_G=0.0002,
        lr_D=0.00005,
        beta1=0.5,
        lambda_cycle=5.0,
        lambda_perceptual=0.2,
        lambda_tissue=0.5,
        lambda_edge=1.0,
        inner_lr=0.001,
        inner_steps=5,
    ):
        # ── Networks ──────────────────────────────────────────────────────────
        self.G_CT2MRI = AttentionGenerator().to(DEVICE)
        self.G_MRI2CT = AttentionGenerator().to(DEVICE)
        self.D_CT     = Discriminator().to(DEVICE)
        self.D_MRI    = Discriminator().to(DEVICE)

        # ── Standard Losses ───────────────────────────────────────────────────
        self.gan_loss   = LSGANLoss().to(DEVICE)
        self.cycle_loss = nn.L1Loss()

        # ── Brain-Specific Losses ─────────────────────────────────────────────
        self.perceptual_loss = PerceptualLoss().to(DEVICE)
        self.tissue_loss     = TissueSegmentationLoss().to(DEVICE)
        self.edge_loss       = EdgePreservationLoss().to(DEVICE)

        # ── Hyperparameters ───────────────────────────────────────────────────
        self.lambda_cycle      = lambda_cycle
        self.lambda_perceptual = lambda_perceptual
        self.lambda_tissue     = lambda_tissue
        self.lambda_edge       = lambda_edge
        self.inner_lr          = inner_lr
        self.inner_steps       = inner_steps

        # ── Optimisers ────────────────────────────────────────────────────────
        self.opt_G = optim.Adam(
            itertools.chain(self.G_CT2MRI.parameters(),
                            self.G_MRI2CT.parameters()),
            lr=lr_G, betas=(beta1, 0.999)
        )
        self.opt_D_CT  = optim.Adam(self.D_CT.parameters(),
                                    lr=lr_D, betas=(beta1, 0.999))
        self.opt_D_MRI = optim.Adam(self.D_MRI.parameters(),
                                    lr=lr_D, betas=(beta1, 0.999))

        print("=" * 70)
        print("AttentionFOMAML_BrainCycleGAN — Model 5 Initialised")
        print("=" * 70)
        print(f"  Generator : AttentionGAN (9 content imgs + 10 attn maps)")
        print(f"  Meta-learn: FOMAML  inner_lr={inner_lr}  steps={inner_steps}")
        print(f"  lr_G={lr_G}  lr_D={lr_D}")
        print(f"  lambda_cycle={lambda_cycle}  lambda_perc={lambda_perceptual}")
        print(f"  lambda_tissue={lambda_tissue}  lambda_edge={lambda_edge}")
        print(f"  All 3 brain losses ACTIVE")
        print("=" * 70)

    # ─── Helper: safe generator call with tuple unpacking ─────────────────────

    @staticmethod
    def _gen(G, x):
        """
        Call an AttentionGenerator and return (image, attn_maps).

        AttentionGenerator.forward() always returns a tuple.
        This helper makes all callers readable and prevents accidental
        use of the tuple as a raw tensor.

        Args:
            G: AttentionGenerator module
            x: input image tensor (B, 3, H, W)

        Returns:
            image     : (B, 3, H, W)
            attn_maps : (B, 10, H, W) — can be ignored with _
        """
        return G(x)

    # ─── FOMAML Inner Loop ────────────────────────────────────────────────────

    def _fomaml_inner_loop(self, support_batch):
        """
        Fast adaptation on the support set (inner loop).

        Steps:
          1. Deep-copy generators — NEVER modify originals in inner loop.
          2. Run inner_steps of SGD on the support batch.
             Loss = lambda_cycle * L_cycle + lambda_tissue * L_tissue
             (Perceptual and edge losses omitted for inner loop stability.)
          3. Return adapted generators.

        Attention maps from adapted generators are unpacked but discarded
        here — only image tensors enter the loss functions.

        Reference: Finn et al., MAML (ICML 2017), Algorithm 1.
        """
        real_CT  = support_batch['ct'].to(DEVICE)
        real_MRI = support_batch['mri'].to(DEVICE)

        adapted_CT2MRI = copy.deepcopy(self.G_CT2MRI)
        adapted_MRI2CT = copy.deepcopy(self.G_MRI2CT)

        inner_opt = optim.SGD(
            itertools.chain(adapted_CT2MRI.parameters(),
                            adapted_MRI2CT.parameters()),
            lr=self.inner_lr
        )

        for _ in range(self.inner_steps):
            fake_MRI, _ = self._gen(adapted_CT2MRI, real_CT)
            fake_CT,  _ = self._gen(adapted_MRI2CT, real_MRI)

            recon_CT,  _ = self._gen(adapted_MRI2CT, fake_MRI)
            recon_MRI, _ = self._gen(adapted_CT2MRI, fake_CT)

            loss_cycle = (self.cycle_loss(recon_CT,  real_CT) +
                          self.cycle_loss(recon_MRI, real_MRI))

            loss_tissue = (self.tissue_loss(real_MRI, fake_MRI) +
                           self.tissue_loss(real_CT,  fake_CT))

            loss = self.lambda_cycle * loss_cycle + self.lambda_tissue * loss_tissue

            inner_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                itertools.chain(adapted_CT2MRI.parameters(),
                                adapted_MRI2CT.parameters()),
                max_norm=1.0
            )
            inner_opt.step()

        return adapted_CT2MRI, adapted_MRI2CT

    # ─── Outer Loop: Generator Losses ─────────────────────────────────────────

    def _query_generator_losses(self, adapted_CT2MRI, adapted_MRI2CT,
                                 qry_CT, qry_MRI):
        """
        Compute all 5 generator losses on the query set (outer loop).

        Uses ADAPTED generators for the forward pass, but gradients
        ultimately update the ORIGINAL model via FOMAML gradient transfer.

        Returns:
            total_loss  : scalar tensor (requires_grad=True for FOMAML)
            fake_CT     : detached for discriminator update
            fake_MRI    : detached for discriminator update
            loss_dict   : individual loss values as Python floats
            attn_CT2MRI : (B, 10, H, W) attention maps for logging
            attn_MRI2CT : (B, 10, H, W) attention maps for logging
        """
        fake_MRI, attn_CT2MRI = self._gen(adapted_CT2MRI, qry_CT)
        fake_CT,  attn_MRI2CT = self._gen(adapted_MRI2CT, qry_MRI)

        recon_CT,  _ = self._gen(adapted_MRI2CT, fake_MRI)
        recon_MRI, _ = self._gen(adapted_CT2MRI, fake_CT)

        # 1. Adversarial (discriminator receives image only — no attn maps)
        loss_adv = (self.gan_loss(self.D_MRI(fake_MRI), True) +
                    self.gan_loss(self.D_CT(fake_CT),   True))

        # 2. Cycle consistency
        loss_cycle = (self.cycle_loss(recon_CT,  qry_CT) +
                      self.cycle_loss(recon_MRI, qry_MRI))

        # 3. Perceptual (VGG16 feature space)
        loss_perc = (self.perceptual_loss(qry_MRI, fake_MRI) +
                     self.perceptual_loss(qry_CT,  fake_CT))

        # 4. Tissue segmentation (GM / WM / CSF)
        loss_tissue = (self.tissue_loss(qry_MRI, fake_MRI) +
                       self.tissue_loss(qry_CT,  fake_CT))

        # 5. Edge preservation (Sobel)
        loss_edge = (self.edge_loss(qry_MRI, fake_MRI) +
                     self.edge_loss(qry_CT,  fake_CT))

        total = (loss_adv
                 + self.lambda_cycle      * loss_cycle
                 + self.lambda_perceptual * loss_perc
                 + self.lambda_tissue     * loss_tissue
                 + self.lambda_edge       * loss_edge)

        loss_dict = {
            'G_adv':    loss_adv.item(),
            'G_cycle':  loss_cycle.item(),
            'G_perc':   loss_perc.item(),
            'G_tissue': loss_tissue.item(),
            'G_edge':   loss_edge.item(),
        }

        return total, fake_CT, fake_MRI, loss_dict, attn_CT2MRI, attn_MRI2CT

    # ─── Discriminator Losses ─────────────────────────────────────────────────

    def _discriminator_losses(self, real_CT, real_MRI, fake_CT, fake_MRI):
        """
        Standard CycleGAN discriminator update.

        0.5 multiplier prevents the discriminator from learning too fast
        relative to the generator — standard CycleGAN practice.

        fake_CT and fake_MRI must be DETACHED so gradients do not flow
        back through the generator during the discriminator update.
        """
        loss_D_CT = 0.5 * (self.gan_loss(self.D_CT(real_CT),           True) +
                            self.gan_loss(self.D_CT(fake_CT.detach()),   False))
        loss_D_MRI = 0.5 * (self.gan_loss(self.D_MRI(real_MRI),          True) +
                             self.gan_loss(self.D_MRI(fake_MRI.detach()), False))
        return loss_D_CT, loss_D_MRI

    # ─── Full Meta-Training Step ──────────────────────────────────────────────

    def meta_train_step(self, meta_batch):
        """
        Full FOMAML meta-training step.

        For each task in the meta-batch:
          1. Inner loop: adapt generators on support set
          2. Outer loop: compute all 5 losses on query set
          3. FOMAML gradient transfer:
             grad_orig <- grad_adapted  (first-order approximation)

        After all tasks:
          4. Average gradients across tasks, then meta-optimizer step
          5. Update discriminators once per meta-iteration

        Reference: Nichol et al. (2018), Equation 5.
        """
        self.opt_G.zero_grad()
        self.opt_D_CT.zero_grad()
        self.opt_D_MRI.zero_grad()

        meta_losses  = defaultdict(list)
        all_fake_CT  = []
        all_fake_MRI = []
        all_real_CT  = []
        all_real_MRI = []

        for support_loader, query_loader in meta_batch:
            # Step 1: inner loop
            support_batch           = next(iter(support_loader))
            adapted_CT2MRI, adapted_MRI2CT = self._fomaml_inner_loop(support_batch)

            # Step 2: outer loop
            query_batch = next(iter(query_loader))
            qry_CT  = query_batch['ct'].to(DEVICE)
            qry_MRI = query_batch['mri'].to(DEVICE)

            (query_loss, fake_CT_q, fake_MRI_q,
             loss_dict, _, _) = self._query_generator_losses(
                adapted_CT2MRI, adapted_MRI2CT, qry_CT, qry_MRI
            )

            # Step 3: FOMAML gradient transfer
            # Backprop through ADAPTED model gives grad_adapted.
            # Copy those gradients onto the ORIGINAL model parameters.
            # This is the first-order approximation — no second-order Hessian.
            query_loss.backward()

            with torch.no_grad():
                for orig_p, adpt_p in zip(self.G_CT2MRI.parameters(),
                                           adapted_CT2MRI.parameters()):
                    if adpt_p.grad is not None:
                        orig_p.grad = (adpt_p.grad.clone()
                                       if orig_p.grad is None
                                       else orig_p.grad + adpt_p.grad.clone())

                for orig_p, adpt_p in zip(self.G_MRI2CT.parameters(),
                                           adapted_MRI2CT.parameters()):
                    if adpt_p.grad is not None:
                        orig_p.grad = (adpt_p.grad.clone()
                                       if orig_p.grad is None
                                       else orig_p.grad + adpt_p.grad.clone())

            all_fake_CT.append(fake_CT_q.detach())
            all_fake_MRI.append(fake_MRI_q.detach())
            all_real_CT.append(qry_CT)
            all_real_MRI.append(qry_MRI)

            meta_losses['G_total'].append(query_loss.item())
            for k, v in loss_dict.items():
                meta_losses[k].append(v)

        # Step 4: average gradients and meta-optimizer step
        n_tasks = len(meta_batch)
        with torch.no_grad():
            for p in itertools.chain(self.G_CT2MRI.parameters(),
                                     self.G_MRI2CT.parameters()):
                if p.grad is not None:
                    p.grad /= n_tasks

        torch.nn.utils.clip_grad_norm_(
            itertools.chain(self.G_CT2MRI.parameters(),
                            self.G_MRI2CT.parameters()),
            max_norm=5.0
        )
        self.opt_G.step()

        # Step 5: discriminator update (once per meta-iteration)
        real_CT_all  = torch.cat(all_real_CT,  dim=0)
        real_MRI_all = torch.cat(all_real_MRI, dim=0)
        fake_CT_all  = torch.cat(all_fake_CT,  dim=0)
        fake_MRI_all = torch.cat(all_fake_MRI, dim=0)

        loss_D_CT, loss_D_MRI = self._discriminator_losses(
            real_CT_all, real_MRI_all, fake_CT_all, fake_MRI_all
        )

        self.opt_D_CT.zero_grad()
        loss_D_CT.backward()
        torch.nn.utils.clip_grad_norm_(self.D_CT.parameters(), max_norm=5.0)
        self.opt_D_CT.step()

        self.opt_D_MRI.zero_grad()
        loss_D_MRI.backward()
        torch.nn.utils.clip_grad_norm_(self.D_MRI.parameters(), max_norm=5.0)
        self.opt_D_MRI.step()

        meta_losses['D_CT'].append(loss_D_CT.item())
        meta_losses['D_MRI'].append(loss_D_MRI.item())

        return {k: float(np.mean(v)) for k, v in meta_losses.items()}

    # ─── Inference ────────────────────────────────────────────────────────────

    def generate(self, real_CT, real_MRI):
        """
        Generate fake images and return attention maps for visualisation.

        Returns:
            fake_CT     : (B, 3, H, W)
            fake_MRI    : (B, 3, H, W)
            attn_CT2MRI : (B, 10, H, W)
            attn_MRI2CT : (B, 10, H, W)
        """
        with torch.no_grad():
            fake_MRI, attn_CT2MRI = self._gen(self.G_CT2MRI, real_CT)
            fake_CT,  attn_MRI2CT = self._gen(self.G_MRI2CT, real_MRI)
        return fake_CT, fake_MRI, attn_CT2MRI, attn_MRI2CT

    def train_mode(self):
        for net in [self.G_CT2MRI, self.G_MRI2CT, self.D_CT, self.D_MRI]:
            net.train()

    def eval_mode(self):
        for net in [self.G_CT2MRI, self.G_MRI2CT, self.D_CT, self.D_MRI]:
            net.eval()
