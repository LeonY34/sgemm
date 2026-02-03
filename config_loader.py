import os
from typing import Dict, Optional


def resolve_config_path(config_path: Optional[str], base_dir: str) -> str:
    if not config_path:
        config_path = os.environ.get("CONFIG") or "config.env"
    if not os.path.isabs(config_path):
        config_path = os.path.join(base_dir, config_path)
    return config_path


def load_config(config_path: str) -> Dict[str, str]:
    cfg: Dict[str, str] = {}
    if not os.path.exists(config_path):
        return cfg
    with open(config_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if (value.startswith("\"") and value.endswith("\"")) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            if key:
                cfg[key] = value
    return cfg