# -*- coding: utf-8 -*-
"""
data/sampler.py

MetaBrainSampler — FOMAML task sampler.

FOMAML treats each (support, query) pair as one "task":
    - Support set (k_shot images) -> inner loop fast adaptation
    - Query set (query_size images) -> outer loop meta-gradient

Analogy: each task is a "mini-hospital". The support set is the 5 new
cases the model sees when arriving. The query set is unseen cases it
must handle. The meta-gradient teaches the model's STARTING POINT to be
maximally adaptable to new hospitals with minimal data.

Reference: Finn et al., "MAML" (ICML 2017)

Author: Esandu Obadaarachchi
Date  : March 2026
"""

import random
from torch.utils.data import DataLoader, Subset


class MetaBrainSampler:
    """
    Samples (support, query) task pairs for FOMAML meta-training.

    Each call to sample_task() returns:
        sup_loader: DataLoader with k_shot images (inner loop)
        qry_loader: DataLoader with query_size images (outer loop)

    Each call to sample_meta_batch() returns num_tasks such pairs,
    which form one full meta-training iteration.
    """

    def __init__(self, dataset, k_shot=5, query_size=10, num_tasks=4):
        """
        Args:
            dataset   : BrainCTMRIDataset instance
            k_shot    : Number of support images per task (few-shot = 5)
            query_size: Number of query images per task
            num_tasks : Number of tasks per meta-iteration
        """
        self.dataset    = dataset
        self.k_shot     = k_shot
        self.query_size = query_size
        self.num_tasks  = num_tasks
        self.indices    = list(range(len(dataset)))

        print(f"MetaBrainSampler: k_shot={k_shot}, query={query_size}, tasks/iter={num_tasks}")

    def sample_task(self):
        """
        Sample one (support_loader, query_loader) task pair.

        Randomly selects k_shot + query_size indices without replacement,
        splits them into support and query subsets, and wraps each in a
        DataLoader.

        Returns:
            sup_loader: DataLoader (k_shot images)
            qry_loader: DataLoader (query_size images)
        """
        n       = min(self.k_shot + self.query_size, len(self.indices))
        chosen  = random.sample(self.indices, n)
        sup_idx = chosen[:self.k_shot]
        qry_idx = chosen[self.k_shot:]

        sup_loader = DataLoader(
            Subset(self.dataset, sup_idx),
            batch_size=self.k_shot,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        qry_loader = DataLoader(
            Subset(self.dataset, qry_idx),
            batch_size=self.query_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        return sup_loader, qry_loader

    def sample_meta_batch(self):
        """
        Sample num_tasks (support, query) pairs for one meta-iteration.

        Returns:
            list of (sup_loader, qry_loader) tuples, length = num_tasks
        """
        return [self.sample_task() for _ in range(self.num_tasks)]
