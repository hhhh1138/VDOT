"""Configurable asset locations; no site-specific model paths."""

import os
from pathlib import Path


def model_path(relative):
    return str(Path(os.environ.get("VDOT_MODELS_ROOT", "wan_models")) / relative)


def required_asset(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"This optional initialization requires the {name} environment variable.")
    return value
