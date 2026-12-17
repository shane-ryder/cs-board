#!/usr/bin/env python3
"""Style pack loader + image-prompt builder.

Style packs live in ../styles/style_packs.json (relative to the project root).
    from whiteboard.styles import load_style, all_styles, build_asset_prompt
    st = load_style("comic_ink")
    prompt = build_asset_prompt(st, "American shipping port with cargo ship and gantry cranes")
"""
from __future__ import annotations

import json
from pathlib import Path

PACKS_PATH = Path(__file__).resolve().parent / "style_packs.json"

STYLE_SUFFIX = (
    " 16:9 wide landscape composition, single clear scene centered with generous margins. "
    "No text, no letters, no numbers, no logos, no brand marks, no watermark, "
    "no frame, no border."
)


def all_styles() -> dict:
    with open(PACKS_PATH, encoding="utf-8") as f:
        return json.load(f)["styles"]


def load_style(sid: str) -> dict:
    styles = all_styles()
    if sid not in styles:
        raise KeyError(f"unknown style {sid!r}; available: {', '.join(styles)}")
    st = dict(styles[sid])
    st["id"] = sid
    return st


def build_asset_prompt(style: dict, subject: str) -> str:
    avoid = style.get("avoid", "")
    parts = [style["recipe"]]
    if avoid:
        parts.append(avoid[0].upper() + avoid[1:] + ".")
    parts.append("Scene: " + subject.rstrip(". ") + ".")
    return " ".join(parts) + STYLE_SUFFIX
