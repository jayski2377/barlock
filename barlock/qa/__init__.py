"""Automated 3-gate biometric, beard/headwear, and lip-sync quality inspector."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = ["ClipQualityInspector"]


def __getattr__(name: str) -> Any:
    if name == "ClipQualityInspector":
        return importlib.import_module("barlock.qa.inspector").ClipQualityInspector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
