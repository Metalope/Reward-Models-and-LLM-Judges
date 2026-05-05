"""Utility for overriding config values from command line arguments."""

import copy
from typing import Any


def override_config(config: dict, overrides: list) -> dict:
    """Apply command-line overrides to a config dict.

    Format: key.subkey=value
    Example: policy.model=Qwen/Qwen3-4B
    """
    config = copy.deepcopy(config)

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override format: {override}. Expected key=value")

        key_path, value = override.split("=", 1)
        keys = key_path.split(".")

        # Navigate to the parent dict
        current = config
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]

        # Set the value with type inference
        current[keys[-1]] = _infer_type(value)

    return config


def _infer_type(value: str) -> Any:
    """Infer the type of a string value."""
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.lower() == "null" or value.lower() == "none":
        return None

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        pass

    # Handle lists
    if value.startswith("[") and value.endswith("]"):
        items = value[1:-1].split(",")
        return [_infer_type(item.strip()) for item in items if item.strip()]

    return value
