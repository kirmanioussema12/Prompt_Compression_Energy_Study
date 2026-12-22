"""Small config and reproducibility helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed: int) -> None:
    """Best-effort determinism for data selection and any stochastic compressor."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass
