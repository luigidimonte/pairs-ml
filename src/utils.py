"""Shared helpers: project paths, config loading, reproducibility."""
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    """Load config.yaml (default: the one at the project root)."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Fix the random seeds used across the project."""
    random.seed(seed)
    np.random.seed(seed)
