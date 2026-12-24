"""Tier 3D Streamlit application package. The dashboard is imported on first use, so the launcher starts fast."""

from __future__ import annotations

from typing import Any

__all__ = ["get_tracking_launch_commands", "render_dashboard"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from biocrrl.app import dashboard

        return getattr(dashboard, name)
    raise AttributeError(f"module 'biocrrl.app' has no attribute {name!r}")
