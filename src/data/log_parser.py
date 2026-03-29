"""
Log Parser — wraps Drain3 for online log template extraction.

KEY CONCEPT: WHY LOG PARSING MATTERS
--------------------------------------
Raw HDFS logs look like:
  "081109 203518 143 INFO dfs.DataNode$PacketResponder: Received block
   blk_-1608999687919862906 of size 67108864 from /10.250.19.102"

The block ID and IP are DIFFERENT for every log line, but they represent the
SAME event type. If we feed raw text to a transformer, it sees millions of
unique tokens and never learns the pattern.

Drain3 solves this by extracting a TEMPLATE:
  "Received block <*> of size <*> from <*>"

This is the exact same insight as how humans read logs — we ignore the
variable parts and focus on the pattern.

DRAIN ALGORITHM (simplified):
  1. Parse log line → tokenize by whitespace
  2. Route through a prefix tree (first 2 tokens = depth)
  3. Find most similar existing template using token similarity
  4. If similarity > threshold → merge into template (replace diff tokens with <*>)
  5. If no match → create new template

This is an ONLINE algorithm — it processes logs one at a time as they arrive,
perfect for streaming production systems.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


@dataclass
class ParsedLog:
    """Structured representation of a single parsed log line."""

    raw: str           # original log line
    template: str      # Drain3-extracted template (variable parts replaced with <*>)
    component: str     # log component/service name
    level: str         # INFO | WARN | ERROR | FATAL etc.
    message: str       # message portion only


class HDFSLogParser:
    """
    Parses raw HDFS log lines into structured ParsedLog objects.

    HDFS log format:
        <Date> <Time> <Pid> <Level> <Component>: <Content>
        081109 203518 143 INFO dfs.DataNode$PacketResponder: Received block ...
    """

    # Regex to split the fixed header fields from the free-text content
    _HEADER_RE = re.compile(
        r"^(?P<date>\d{6})\s+"
        r"(?P<time>\d{6})\s+"
        r"(?P<pid>\d+)\s+"
        r"(?P<level>\w+)\s+"
        r"(?P<component>[\w.$]+):\s+"
        r"(?P<content>.+)$"
    )

    def __init__(self, config: dict[str, Any]) -> None:
        drain_cfg = config["preprocessing"]["drain3"]
        self._miner = self._build_miner(drain_cfg)

    @staticmethod
    def _build_miner(drain_cfg: dict[str, Any]) -> TemplateMiner:
        tm_config = TemplateMinerConfig()
        tm_config.drain_sim_th = drain_cfg["sim_thresh"]
        tm_config.drain_depth = drain_cfg["depth"]
        tm_config.drain_max_children = drain_cfg["max_children"]
        # Don't persist state to disk during training — keep it in memory
        return TemplateMiner(config=tm_config)

    def parse(self, raw_line: str) -> ParsedLog:
        """Parse a single raw HDFS log line."""
        raw_line = raw_line.strip()
        match = self._HEADER_RE.match(raw_line)

        if match:
            level = match.group("level")
            component = match.group("component")
            content = match.group("content")
        else:
            # Malformed line — treat the whole thing as content
            level = "UNKNOWN"
            component = "UNKNOWN"
            content = raw_line

        # Drain3: add log line, get back the matched/created template
        result = self._miner.add_log_message(content)
        template = result["template_mined"] if result else content

        return ParsedLog(
            raw=raw_line,
            template=template,
            component=component,
            level=level,
            message=content,
        )

    def parse_file(self, log_path: str | Path) -> list[ParsedLog]:
        """Parse every line in a log file."""
        log_path = Path(log_path)
        parsed = []
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    parsed.append(self.parse(line))
        return parsed
