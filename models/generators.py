# -*- coding: utf-8 -*-
"""
models/generators.py

ResNetBlock and AttentionGenerator for Model 5.

AttentionGenerator returns a TUPLE: (image, attention_maps).
Every caller must unpack this tuple. Use the _gen() helper in
training/model.py for clean single-line unpacking.

References:
  - Tang et al., "AttentionGAN" (TNNLS 2021)
  - He et al.,  "Deep Residual Learning" (CVPR 2016)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ─── ResNet Block ─────────────────────────────────────────────────────────────

class ResNetBlock(nn.Module):
    """
    Residual block with reflection padding.

    Why reflection padding?
        Zero padding introduces artificial black borders.
        Reflection padding mirrors the image edge — more realistic for
        brain MRI which has meaningful content near image boundaries.

    Used inside AttentionGenerator's transformer stage (9 blocks by default).
    """

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=0)
        self.norm1 = nn.InstanceNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=0)
        self.norm2 = nn.InstanceNorm2d(channels)

    def forward(self, x):
        out = F.pad(x, (1, 1, 1, 1), 'reflect')
        out = F.relu(self.norm1(self.conv1(out)))
        out = F.pad(out, (1, 1, 1, 1), 'reflect')
        out = self.norm2(self.conv2(out))
        return x + out   # Residual connection: output = input + delta


# ─── Attention Generator ──────────────────────────────────────────────────────

class AttentionGenerator(nn.Module):
    """
    AttentionGAN Generator — the novel spatial component of Model 5.

    What attention adds over a standard ResNet generator:
        Standard ResNet (Models 1 and 2) outputs ONE image directly.
        AttentionGAN generates 9 content images + 10 soft attention maps,
        then combines them:

            output = sum_{i=0}^{8} (content_i * attn_i)
                     + input * attn_9

        The 10th attention map decides "where to keep the input unchanged".
        This is especially valuable for brain MRI: background skull regions
        can be copied from input while sulci and ventricles are translated.

    OUTPUT CONTRACT — IMPORTANT:
        forward() always returns a TUPLE: (output_image, attention_maps)
            output_image  : (B, 3, H, W)   — generated image in [-1, 1]
            attention_maps: (B, 10, H, W)  — raw softmax attention weights

        Never call this module expecting a single tensor.
        Use _gen() in training/model.py to unpack safely.

    Architecture:
        Encoder:     7x7 conv + 2 stride-2 downsamples  (3 -> 64 -> 128 -> 256 ch)
        Transformer: n_blocks ResNet blocks              (256 ch latent)
        Content dec: 2 transposed convs + 27 ch output  (-> 9 RGB images)
        Attn dec:    2 transposed convs + 10 ch softmax (-> 10 maps)

    Gradient checkpointing on the encoder reduces VRAM usage — important
    when running on Colab or VastAI with limited GPU memory.

    Reference: Tang et al., "AttentionGAN: Unpaired Image-to-Image Translation
    using Attention-Guided Generative Adversarial Networks", TNNLS 2021.
    """

    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        super().__init__()

        # ── Encoder ───────────────────────────────────────────────────────────
        self.enc_conv1 = nn.Conv2d(input_nc, ngf,      7, padding=0)
        self.enc_norm1 = nn.InstanceNorm2d(ngf)
        self.enc_conv2 = nn.Conv2d(ngf,      ngf * 2,  3, stride=2, padding=1)
        self.enc_norm2 = nn.InstanceNorm2d(ngf * 2)
        self.enc_conv3 = nn.Conv2d(ngf * 2,  ngf * 4,  3, stride=2, padding=1)
        self.enc_norm3 = nn.InstanceNorm2d(ngf * 4)

        # ── Transformer (ResNet blocks) ────────────────────────────────────────
        self.transformer = nn.Sequential(
            *[ResNetBlock(ngf * 4) for _ in range(n_blocks)]
        )

        # ── Content Decoder: generates 9 RGB images (27 output channels) ──────
        self.cnt_up1   = nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2, padding=1, output_padding=1)
        self.cnt_norm1 = nn.InstanceNorm2d(ngf * 2)
        self.cnt_up2   = nn.ConvTranspose2d(ngf * 2, ngf,     3, stride=2, padding=1, output_padding=1)
        self.cnt_norm2 = nn.InstanceNorm2d(ngf)
        self.cnt_out   = nn.Conv2d(ngf, 27, 1, padding=0)   # 9 images x 3 channels

        # ── Attention Decoder: generates 10 attention maps ────────────────────
        self.att_up1   = nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2, padding=1, output_padding=1)
        self.att_norm1 = nn.InstanceNorm2d(ngf * 2)
        self.att_up2   = nn.ConvTranspose2d(ngf * 2, ngf,     3, stride=2, padding=1, output_padding=1)
        self.att_norm2 = nn.InstanceNorm2d(ngf)
        self.att_out   = nn.Conv2d(ngf, 10, 1, padding=0)   # 10 attention weights

        self.tanh = nn.Tanh()

    def _encode(self, x):
        """Encode input through 3 conv layers with reflection padding."""
        x = F.pad(x, (3, 3, 3, 3), 'reflect')
        x = F.relu(self.enc_norm1(self.enc_conv1(x)))
        x = F.relu(self.enc_norm2(self.enc_conv2(x)))
        x = F.relu(self.enc_norm3(self.enc_conv3(x)))
        return x

    def forward(self, input_img):
        """
        Args:
            input_img: (B, 3, 256, 256) in [-1, 1]

        Returns:
            output_img    : (B, 3, 256, 256) in [-1, 1]
            attention_maps: (B, 10, 256, 256) — softmax attention weights
        """
        # Encode (gradient checkpoint saves VRAM by recomputing on backward)
        x = checkpoint(self._encode, input_img, use_reentrant=False)

        # Transform
        x = self.transformer(x)

        # Content branch: 9 RGB images
        cnt = F.relu(self.cnt_norm1(self.cnt_up1(x)))
        cnt = F.relu(self.cnt_norm2(self.cnt_up2(cnt)))
        cnt = self.tanh(self.cnt_out(cnt))                        # (B, 27, H, W)
        content_imgs = [cnt[:, i * 3:(i + 1) * 3, :, :] for i in range(9)]

        # Attention branch: 10 softmax maps (sum to 1 across channels)
        att = F.relu(self.att_norm1(self.att_up1(x)))
        att = F.relu(self.att_norm2(self.att_up2(att)))
        att = self.att_out(att)                                   # (B, 10, H, W)
        att = F.softmax(att, dim=1)
        att_maps = [att[:, i:i + 1, :, :].expand(-1, 3, -1, -1) for i in range(10)]

        # Weighted combination
        output = sum(content_imgs[i] * att_maps[i] for i in range(9))
        output = output + input_img * att_maps[9]                 # identity skip

        # Return raw (B, 10, H, W) attention for logging / visualisation
        return output, att
