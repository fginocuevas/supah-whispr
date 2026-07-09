from pathlib import Path

import yaml

from whispr.config.schema import WhisprConfig


def load_config(path: Path) -> WhisprConfig:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return WhisprConfig.model_validate(data)
