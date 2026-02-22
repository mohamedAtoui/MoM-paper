"""Shared utilities for MoM paper experiments."""

import logging
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
CONFIG_PATH = PROJECT_ROOT / "experiments" / "config.yaml"

logger = logging.getLogger(__name__)


# ── Logging ────────────────────────────────────────────────────────────────
def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger for experiment output."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ── Reproducibility ───────────────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── Directory management ──────────────────────────────────────────────────
def ensure_dirs() -> None:
    """Create all necessary output directories."""
    for d in [RAW_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, RESULTS_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ── Configuration ─────────────────────────────────────────────────────────
def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file."""
    config_path = path or CONFIG_PATH
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── Model name cleaning ──────────────────────────────────────────────────
def clean_model_name(raw_name: str, aliases: dict[str, str] | None = None) -> str:
    """Convert SWE-bench experiments directory name to a readable label.

    Parameters
    ----------
    raw_name : str
        Raw directory name, e.g. ``"20240620_sweagent_claude3.5sonnet"``.
    aliases : dict, optional
        Manual overrides mapping raw names to display labels.

    Returns
    -------
    str
        Human-readable model name.
    """
    if aliases and raw_name in aliases:
        return aliases[raw_name]

    # Strip leading YYYYMMDD_ date prefix
    name = re.sub(r"^\d{8}_", "", raw_name)
    # Replace separators with spaces, title-case
    name = name.replace("_", " ").replace("-", " ")
    # Collapse multiple spaces
    name = re.sub(r"\s+", " ", name).strip()
    return name.title()
