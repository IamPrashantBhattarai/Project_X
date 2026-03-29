"""
HDFS Dataset Loader — downloads and prepares the LogHub HDFS dataset.

KEY CONCEPT: THE LOGHUB HDFS DATASET
--------------------------------------
The HDFS dataset from LogHub is the de-facto standard benchmark for log
anomaly detection research. It comes from a Hadoop cluster running on Amazon
EC2 and was manually labeled.

Structure:
  HDFS.log          → raw log file with 11M+ lines
  anomaly_label.csv → per-block-ID labels (Normal / Anomaly)

IMPORTANT: Labels are at the BLOCK level, not the line level.
  - One HDFS operation (write/read a file) = one "block sequence"
  - A block ID like "blk_-1608999687919862906" appears in multiple log lines
  - The label says: "did ANY log line in this block sequence indicate an anomaly?"

This means our task is SEQUENCE CLASSIFICATION:
  Group log lines by block ID → classify the block as Normal or Anomalous.
  This is harder than single-line classification and more realistic.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.log_parser import HDFSLogParser, ParsedLog


# Regex to extract block IDs from HDFS log content
_BLOCK_ID_RE = re.compile(r"(blk_-?\d+)")


def load_hdfs_raw(
    log_path: str | Path,
    label_path: str | Path,
    config: dict[str, Any],
    max_lines: int | None = None,
) -> pd.DataFrame:
    """
    Load and parse the HDFS log + label files into a labeled DataFrame.

    Each row = one LOG LINE with its block-level label.

    Args:
        log_path:   Path to HDFS.log
        label_path: Path to anomaly_label.csv  (columns: BlockId, Label)
        config:     Project config dict
        max_lines:  Limit for development/testing (None = load all)

    Returns:
        DataFrame with columns:
            raw, template, component, level, message, block_id, label
    """
    log_path = Path(log_path)
    label_path = Path(label_path)

    # 1. Load block-level labels: BlockId → 0/1
    label_df = pd.read_csv(label_path)
    label_df.columns = label_df.columns.str.strip()
    label_map: dict[str, int] = {
        row["BlockId"]: (0 if row["Label"] == "Normal" else 1)
        for _, row in label_df.iterrows()
    }
    print(f"Loaded {len(label_map):,} block labels "
          f"({sum(label_map.values()):,} anomalous)")

    # 2. Parse log lines with Drain3
    parser = HDFSLogParser(config)
    records = []

    with open(log_path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            if not line.strip():
                continue

            parsed: ParsedLog = parser.parse(line)

            # Extract block ID from the log content (may have 0 or 1 block IDs)
            block_ids = _BLOCK_ID_RE.findall(parsed.message)
            block_id = block_ids[0] if block_ids else None

            records.append({
                "raw": parsed.raw,
                "template": parsed.template,
                "component": parsed.component,
                "level": parsed.level,
                "message": parsed.message,
                "block_id": block_id,
            })

            if (i + 1) % 500_000 == 0:
                print(f"  Parsed {i + 1:,} lines...")

    df = pd.DataFrame(records)

    # 3. Join block labels onto log lines
    df["label"] = df["block_id"].map(label_map)

    # Lines with no block ID or unknown block ID → drop (they're infra noise)
    before = len(df)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    print(f"Kept {len(df):,}/{before:,} lines with known block labels")

    return df


def aggregate_to_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate log lines into block-level sequences for sequence classification.

    Each row = one block (= one HDFS operation), with:
      - 'sequence': concatenated log templates for that block
      - 'label': 0/1 anomaly label for the block

    KEY CONCEPT: WINDOW-BASED vs SESSION-BASED GROUPING
    ----------------------------------------------------
    Two common strategies in log anomaly detection:
    1. Session-based (what we use): group by block_id. Natural, domain-specific.
       Each session is one logical operation. Clean semantics.
    2. Window-based (alternative): group consecutive N log lines regardless of
       block. Simpler but loses the session context.

    Session-based produces richer, more interpretable features.
    """
    block_df = (
        df.groupby("block_id")
        .agg(
            sequence=("template", lambda x: " [SEP] ".join(x)),  # join templates
            label=("label", "max"),                               # any anomaly = anomalous
            line_count=("message", "count"),
        )
        .reset_index()
    )
    print(f"\nAggregated to {len(block_df):,} block sequences")
    print(f"  Normal:    {(block_df['label'] == 0).sum():,}")
    print(f"  Anomalous: {(block_df['label'] == 1).sum():,}")
    return block_df


def save_processed(df: pd.DataFrame, config: dict[str, Any], filename: str = "hdfs_processed.csv") -> Path:
    """Save processed DataFrame to the processed data directory."""
    out_dir = Path(config["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)
    print(f"Saved processed data → {out_path} ({len(df):,} rows)")
    return out_path
