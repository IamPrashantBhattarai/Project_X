"""
Stratified data splitter — creates train/val/test/reference splits.

KEY CONCEPT: WHY STRATIFIED SPLITTING?
----------------------------------------
HDFS dataset: 97.1% Normal, 2.9% Anomalous.

RANDOM split risk: by pure chance, your test set might have 1% or 4% anomalies.
Your F1-score now depends on the random seed, not the model quality.

STRATIFIED split: each split MIRRORS the original class ratio.
  If training set has 2.9% anomalies → validation and test also have 2.9%.
  sklearn's train_test_split(stratify=labels) handles this automatically.

WHY A REFERENCE SET?
-----------------------
Evidently AI (drift detection) needs a FROZEN BASELINE to compare against.
It asks: "has today's data distribution drifted from what the model was
trained on?"

The reference set is a snapshot of the TEST set distribution at training time.
It NEVER gets updated — it represents "what normal looks like for this model."
When production logs start looking different from the reference set,
Evidently fires a drift alert.

KEY CONCEPT: NEVER USE TEST SET FOR ANYTHING EXCEPT FINAL EVALUATION
----------------------------------------------------------------------
The test set should be touched ONCE — after all experimentation is done.
If you look at test results to make modeling decisions, you've contaminated it.
Use the VALIDATION set for:
  - Early stopping
  - Hyperparameter tuning
  - Model selection
Use the TEST set only for the final published number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def create_splits(
    df: pd.DataFrame,
    config: dict[str, Any],
    label_column: str = "label",
    save: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Create stratified train/val/test/reference splits and optionally save them.

    Args:
        df:           Full labeled DataFrame.
        config:       Project config dict (reads data section).
        label_column: Name of the binary label column.
        save:         If True, write CSV files to config["data"]["splits_dir"].

    Returns:
        Dict with keys: "train", "val", "test", "reference"
    """
    data_cfg = config["data"]
    seed = config["project"]["seed"]

    train_ratio = data_cfg["train_ratio"]
    val_ratio   = data_cfg["val_ratio"]
    test_ratio  = data_cfg["test_ratio"]

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"

    labels = df[label_column].values

    # Step 1: separate train from (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=seed,
    )

    # Step 2: split temp into val and test
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[label_column].values,
        random_state=seed,
    )

    # Step 3: reference set = frozen copy of test set distribution
    # We sample up to 5000 rows to keep it manageable for Evidently
    reference_df = test_df.sample(
        n=min(5000, len(test_df)),
        random_state=seed,
    ).reset_index(drop=True)

    splits = {
        "train": train_df.reset_index(drop=True),
        "val":   val_df.reset_index(drop=True),
        "test":  test_df.reset_index(drop=True),
        "reference": reference_df,
    }

    _print_split_stats(splits, label_column)

    if save:
        splits_dir = Path(data_cfg["splits_dir"])
        splits_dir.mkdir(parents=True, exist_ok=True)
        ref_dir = Path(data_cfg["reference_dir"])
        ref_dir.mkdir(parents=True, exist_ok=True)

        for split_name, split_df in splits.items():
            if split_name == "reference":
                out_path = ref_dir / "reference.csv"
            else:
                out_path = splits_dir / f"{split_name}.csv"
            split_df.to_csv(out_path, index=False)
            print(f"  Saved {split_name} → {out_path}")

    return splits


def _print_split_stats(
    splits: dict[str, pd.DataFrame], label_column: str
) -> None:
    """Print a summary table of split sizes and class distributions."""
    print("\n" + "=" * 60)
    print(f"{'Split':<12} {'Total':>8} {'Normal':>8} {'Anomaly':>8} {'Anomaly%':>10}")
    print("-" * 60)
    for name, df in splits.items():
        total = len(df)
        anomalies = df[label_column].sum()
        normals = total - anomalies
        pct = anomalies / total * 100
        print(f"{name:<12} {total:>8,} {normals:>8,} {anomalies:>8,} {pct:>9.2f}%")
    print("=" * 60 + "\n")


def load_splits(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load pre-saved splits from disk."""
    splits_dir = Path(config["data"]["splits_dir"])
    ref_dir = Path(config["data"]["reference_dir"])
    return {
        "train": pd.read_csv(splits_dir / "train.csv"),
        "val":   pd.read_csv(splits_dir / "val.csv"),
        "test":  pd.read_csv(splits_dir / "test.csv"),
        "reference": pd.read_csv(ref_dir / "reference.csv"),
    }
