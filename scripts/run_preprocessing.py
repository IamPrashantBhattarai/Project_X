"""
Phase 1 Script: Run the full preprocessing pipeline.

Run with:
    python scripts/run_preprocessing.py
    python scripts/run_preprocessing.py --max-lines 100000  (for quick testing)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.config_loader import load_config
from src.data.hdfs_loader import aggregate_to_blocks, load_hdfs_raw, save_processed
from src.data.splitter import create_splits


def main(max_lines: int | None = None) -> None:
    config = load_config()
    raw_dir = Path(config["data"]["raw_dir"])

    log_path = raw_dir / "HDFS.log"
    label_path = raw_dir / "anomaly_label.csv"

    if not log_path.exists():
        print(f"\nERROR: {log_path} not found.")
        print("Download the HDFS dataset from: https://github.com/logpai/loghub")
        print("Place HDFS.log and anomaly_label.csv in data/raw/")
        return

    print("=" * 60)
    print("Step 1/3: Parsing raw HDFS logs...")
    print("=" * 60)
    df_lines = load_hdfs_raw(log_path, label_path, config, max_lines=max_lines)

    print("\n" + "=" * 60)
    print("Step 2/3: Aggregating log lines into block sequences...")
    print("=" * 60)
    df_blocks = aggregate_to_blocks(df_lines)

    # The 'sequence' column is what we feed to the model (concatenated templates)
    # Rename to match the label_column expected by the Dataset class
    df_blocks = df_blocks.rename(columns={"sequence": "message"})
    save_processed(df_blocks, config)

    print("\n" + "=" * 60)
    print("Step 3/3: Creating stratified train/val/test/reference splits...")
    print("=" * 60)
    create_splits(df_blocks, config, label_column="label", save=True)

    print("\nPhase 1 preprocessing complete!")
    print("Next: Run 'make train' (Phase 2) or open notebooks/01_eda_hdfs.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DriftGuard preprocessing pipeline")
    parser.add_argument("--max-lines", type=int, default=None,
                        help="Limit number of raw log lines (for development)")
    args = parser.parse_args()
    main(max_lines=args.max_lines)
