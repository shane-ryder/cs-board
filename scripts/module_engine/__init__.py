"""Vendored whiteboard module engine (stroke-by-stroke -> bold -> instant colour)."""
from .styles import all_styles, build_asset_prompt, load_style
from . import engine

__all__ = ["engine", "load_style", "all_styles", "build_asset_prompt"]
