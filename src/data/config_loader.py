"""
Config loader — reads configs/config.yaml and returns a typed namespace.

WHY A CENTRAL CONFIG FILE?
--------------------------
Hard-coding values (learning_rate = 0.00003) scattered across scripts is a
trap. When you want to reproduce a run or compare two experiments, you'll
have no idea which file to change. A single YAML file + version control means
every experiment is reproducible by just committing the config.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and return the project config as a plain dict.

    Args:
        config_path: Path to config YAML. Defaults to configs/config.yaml
                     relative to the project root.

    Returns:
        Nested dict matching the YAML structure.
    """
    if config_path is None:
        # Walk up from this file to find the project root (contains pyproject.toml)
        here = Path(__file__).resolve()
        root = here
        for _ in range(5):
            root = root.parent
            if (root / "pyproject.toml").exists():
                break
        config_path = root / "configs" / "config.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Allow environment variables to override specific values.
    # Pattern: DRIFTGUARD__SECTION__KEY=value  (double underscore as separator)
    # e.g. DRIFTGUARD__MLFLOW__TRACKING_URI=http://my-server:5000
    _apply_env_overrides(config)

    return config


def _apply_env_overrides(config: dict[str, Any]) -> None:
    """Mutate config in-place with DRIFTGUARD__ env var overrides."""
    prefix = "DRIFTGUARD__"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("__")
        node = config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _cast_env_value(value)


def _cast_env_value(value: str) -> bool | int | float | str:
    """Try to cast env string to bool/int/float, else keep as string."""
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
