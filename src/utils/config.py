"""Configuration loader shared across all team branches."""

from pathlib import Path
from typing import Any, Dict, Union
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Load YAML configuration file into a Python dictionary.

    Args:
        path: Optional path to a YAML config file. Defaults to ``configs/default.yaml``.

    Returns:
        Parsed configuration dictionary.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}, got {type(cfg)}")
    return cfg
