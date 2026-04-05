# -*- coding: utf-8 -*-
"""
data/dataset.py

Dataset class and transform factory for unpaired brain CT-MRI data.

Unpaired means CT[i] and MRI[j] can be from DIFFERENT patients.
CycleGAN's cycle-consistency loss handles the lack of pixel-level
ground truth by enforcing CT -> MRI -> CT round-trip fidelity.

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import os
import random
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from configs.default_config import IMAGE_SIZE


def get_transform(augment: bool = True):
    """
    Build the image transform pipeline.

    Args:
        augment: If True, apply random horizontal flip (used during training).
                 Set to False for validation and evaluation.
    Returns:
        torchvision Compose transform
    """
    ops = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if augment:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])   # -> [-1, 1]
    ]
    return transforms.Compose(ops)


class BrainCTMRIDataset(Dataset):
    """
    Unpaired CT-MRI dataset for brain image translation.

    Each __getitem__ call randomly pairs a CT image with a different MRI
    image. This is intentional — CycleGAN does not require aligned pairs.

    Folder structure expected:
        ct_dir/
            image_001.png
            image_002.png
            ...
        mri_dir/
            image_001.png
            image_002.png
            ...

    Supported image formats: .png, .jpg, .jpeg
    """

    def __init__(self, ct_dir: str, mri_dir: str, transform=None):
        self.ct_dir    = ct_dir
        self.mri_dir   = mri_dir
        self.transform = transform

        exts = ('.png', '.jpg', '.jpeg')
        self.ct_imgs  = sorted([f for f in os.listdir(ct_dir)
                                 if f.lower().endswith(exts)])
        self.mri_imgs = sorted([f for f in os.listdir(mri_dir)
                                 if f.lower().endswith(exts)])

        if len(self.ct_imgs) == 0 or len(self.mri_imgs) == 0:
            raise FileNotFoundError(
                f"No images found. Check ct_dir={ct_dir} and mri_dir={mri_dir}"
            )

        print(f"Dataset: {len(self.ct_imgs)} CT images | {len(self.mri_imgs)} MRI images")

    def __len__(self):
        return max(len(self.ct_imgs), len(self.mri_imgs))

    def __getitem__(self, idx):
        ct_path  = os.path.join(self.ct_dir,  self.ct_imgs[idx % len(self.ct_imgs)])
        mri_idx  = random.randint(0, len(self.mri_imgs) - 1)
        mri_path = os.path.join(self.mri_dir, self.mri_imgs[mri_idx])

        ct  = Image.open(ct_path).convert('RGB')
        mri = Image.open(mri_path).convert('RGB')

        if self.transform:
            ct  = self.transform(ct)
            mri = self.transform(mri)

        return {'ct': ct, 'mri': mri}
