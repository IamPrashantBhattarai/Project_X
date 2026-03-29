"""
PyTorch Dataset for log anomaly detection.

KEY CONCEPT: WHY PYTORCH DATASET + DATALOADER?
-----------------------------------------------
PyTorch separates DATA (Dataset) from ITERATION STRATEGY (DataLoader).

Dataset  → "how do I get sample N?"
DataLoader → "how do I serve batches efficiently during training?"
              (shuffling, multi-process loading, pinned memory for GPU transfer)

This separation is a clean software design pattern that lets you:
  - Swap datasets without touching training code
  - Add augmentation in __getitem__ without changing the loop
  - Use the same DataLoader with different datasets for train/val/test

KEY CONCEPT: __len__ and __getitem__
  These two methods are the ONLY contract PyTorch requires.
  __len__  → total number of samples (needed to know when one epoch is done)
  __getitem__(idx) → single sample as a dict of tensors + label

KEY CONCEPT: Why NOT load everything into GPU memory?
  A 10M log dataset won't fit in GPU RAM (typically 16–80 GB).
  DataLoader loads batches from CPU RAM → GPU just-in-time.
  With pin_memory=True and num_workers>0, CPU preprocessing and GPU compute
  run in PARALLEL — this is how you avoid the "GPU sitting idle waiting for data"
  bottleneck that kills training throughput.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BatchEncoding

from src.data.preprocessor import LogPreprocessor


class LogAnomalyDataset(Dataset):
    """
    PyTorch Dataset that wraps a DataFrame of log messages + labels.

    Each sample returns:
        {
          "input_ids":      LongTensor of shape (seq_len,)
          "attention_mask": LongTensor of shape (seq_len,)
          "labels":         LongTensor scalar  (0 = Normal, 1 = Anomalous)
        }

    We do NOT tokenize in __getitem__ — tokenizing one-at-a-time is slow.
    Instead, we pre-tokenize the ENTIRE dataset once and cache tensors in RAM.
    For 100k logs this is fine. For millions, use HuggingFace datasets with
    memory-mapping (Arrow format) to avoid RAM pressure.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessor: LogPreprocessor,
        text_column: str = "message",
        label_column: str = "label",
    ) -> None:
        self.labels = torch.tensor(df[label_column].values, dtype=torch.long)
        texts = df[text_column].tolist()

        # Pre-tokenize all texts as a single batch with fixed max_length padding
        # so every sample has the same shape (required for stacking in DataLoader)
        encoding: BatchEncoding = preprocessor.process(texts, padding="max_length")

        self.input_ids = encoding["input_ids"]           # (N, max_len)
        self.attention_mask = encoding["attention_mask"] # (N, max_len)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }

    @property
    def class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for imbalanced datasets.

        KEY CONCEPT: CLASS IMBALANCE
        -----------------------------
        HDFS has 2.9% anomalies. If we train naively, the model learns
        "always predict Normal" and gets 97.1% accuracy while being useless.

        Solution: weight the loss so anomalous samples (rare) matter MORE.
        Weight for class c = total_samples / (num_classes * count_of_class_c)

        This is equivalent to oversampling rare classes without duplicating data.
        """
        counts = torch.bincount(self.labels)
        weights = len(self.labels) / (len(counts) * counts.float())
        return weights


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessor: LogPreprocessor,
    batch_size: int = 32,
    num_workers: int = 0,       # Windows: keep 0 (multiprocessing has issues on Win)
    text_column: str = "message",
    label_column: str = "label",
) -> dict[str, DataLoader]:
    """
    Build train/val/test DataLoaders from DataFrames.

    Returns a dict so callers use: loaders["train"], loaders["val"], etc.
    """
    datasets = {
        split: LogAnomalyDataset(df, preprocessor, text_column, label_column)
        for split, df in [("train", train_df), ("val", val_df), ("test", test_df)]
    }

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,           # shuffle training data each epoch
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),  # faster CPU→GPU transfer
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size * 2,  # no grad → can use bigger batch
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
