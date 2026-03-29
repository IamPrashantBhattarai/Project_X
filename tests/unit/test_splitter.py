"""Unit tests for the stratified data splitter."""

import numpy as np
import pandas as pd
import pytest

from src.data.config_loader import load_config
from src.data.splitter import create_splits


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def sample_df():
    """Synthetic DataFrame that mimics HDFS block data."""
    np.random.seed(42)
    n = 1000
    # 5% anomaly rate to test stratification
    labels = np.random.choice([0, 1], size=n, p=[0.95, 0.05])
    return pd.DataFrame({
        "message": [f"log sequence {i}" for i in range(n)],
        "label": labels,
        "block_id": [f"blk_{i}" for i in range(n)],
    })


class TestCreateSplits:

    def test_split_sizes(self, sample_df, config):
        splits = create_splits(sample_df, config, save=False)
        n = len(sample_df)
        assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == n

    def test_no_overlap_between_splits(self, sample_df, config):
        """The same sample must not appear in both train and test."""
        splits = create_splits(sample_df, config, save=False)
        train_idx = set(splits["train"].index)
        val_idx = set(splits["val"].index)
        test_idx = set(splits["test"].index)
        # After reset_index, we compare messages as a proxy for identity
        train_msgs = set(splits["train"]["message"])
        test_msgs = set(splits["test"]["message"])
        assert len(train_msgs & test_msgs) == 0, "Train/test overlap detected!"

    def test_stratification_preserved(self, sample_df, config):
        """Each split should have roughly the same anomaly rate as the full dataset."""
        overall_rate = sample_df["label"].mean()
        splits = create_splits(sample_df, config, save=False)
        for split_name in ["train", "val", "test"]:
            split_rate = splits[split_name]["label"].mean()
            # Allow 3% tolerance
            assert abs(split_rate - overall_rate) < 0.03, (
                f"{split_name} anomaly rate {split_rate:.3f} "
                f"deviates too much from {overall_rate:.3f}"
            )

    def test_all_splits_present(self, sample_df, config):
        splits = create_splits(sample_df, config, save=False)
        assert set(splits.keys()) == {"train", "val", "test", "reference"}

    def test_reference_is_subset_of_test(self, sample_df, config):
        splits = create_splits(sample_df, config, save=False)
        test_msgs = set(splits["test"]["message"])
        ref_msgs = set(splits["reference"]["message"])
        assert ref_msgs.issubset(test_msgs), "Reference set must be a subset of test set"
