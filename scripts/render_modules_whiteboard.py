#!/usr/bin/env python3
"""Narrative-module whiteboard renderer (ported from white-board-drawing engine).

Renders a scene/board to a silent mp4 (voice + subtitles are added later by CS Board's
existing compositing stage).

Usage:
    render_modules_whiteboard.py <job_dir> <modules_plan.json> <output.mp4>

modules_plan.json format:
    {
      "width": 1920, "height": 1080, "fps": 24,
      "style": "fine_ink_flat",           # any id in module_engine/style_packs.json
      "lead": 0.0, "gap": 0.0, "tail": 0.0,
      "scenes": [
        {"sid": "S0", "dur": 29.45,
         "mods": [
           {"image": "module-01.png", "cx": 400, "cy": 250, "w": 720, "start": 0.0}
         ],
         "ops": [
           {"kind": "text", "s": "U.S. imports from China: 21.6% → 9.0%",
            "x": 400, "y": 474, "size": 30, "color": [30, 41, 55], "bold": true,
            "anchor": "mm", "t0": 3.7, "t1": 4.9, "instant": false},
           {"kind": "box", "x0": 740, "y0": 690, "x1": 1180, "y1": 830,
            "fill": [226, 110, 30], "outline": [30, 41, 55], "t": 9.0}
         ]}
      ]
    }

`start` is seconds from the start of the scene. Image paths are resolved against the
job directory then against the plan file's directory. Text/box ops are optional.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from module_engine import engine  # noqa: E402
from module_engine.styles import load_style  # noqa: E402


def _resolve(image: str, job_dir: Path, plan_dir: Path) -> Path:
    p = Path(image)
    if p.is_absolute():
        return p
    cand = job_dir / p
    if cand.exists():
        return cand
    return plan_dir / p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("plan")
    ap.add_argument("output")
    ap.add_argument("--fps", type=int, default=None)
    args = ap.parse_args()

    job_dir = Path(args.job_dir)
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    W = int(plan.get("width", 1920))
    H = int(plan.get("height", 1080))
    FPS = int(args.fps or plan.get("fps", 24))
    style = load_style(str(plan.get("style", "fine_ink_flat")))
    override = plan.get("style_override") or {}
    if isinstance(override, dict) and override:
        style = dict(style)
        for k in ("palette", "line", "pen"):
            if isinstance(override.get(k), dict):
                style[k] = {**style.get(k, {}), **override[k]}
        for k in ("ink_mode", "recipe"):
            if k in override:
                style[k] = override[k]
    scenes = []
    for i, sc in enumerate(plan.get("scenes") or []):
        mods = []
        for m in sc.get("mods") or []:
            img = _resolve(str(m["image"]), job_dir, plan_path.parent)
            if not img.exists():
                raise FileNotFoundError(f"module image not found: {m['image']}")
            tup = (str(img), float(m["cx"]), float(m["cy"]), int(m["w"]), float(m.get("start", 0.0)))
            lw = m.get("line_weight")
            lw_i = int(lw) if isinstance(lw, (int, float)) or (isinstance(lw, str) and lw.strip().isdigit()) else 1
            is_person = bool(m.get("person"))
            mode = str(m.get("mode") or "draw")
            if m.get("maxdraw") is not None or lw_i != 1 or is_person or mode != "draw":
                md = float(m["maxdraw"]) if m.get("maxdraw") is not None else 6.0
                tup = (*tup, md, lw_i, is_person, mode)
            mods.append(tup)
        ops = []
        for op in sc.get("ops") or []:
            o = dict(op)
            for key in ("color", "fill", "outline"):
                if key in o and isinstance(o[key], list):
                    o[key] = tuple(o[key])
            ops.append(o)
        scenes.append({"sid": str(sc.get("sid", f"S{i}")), "dur": float(sc["dur"]), "mods": mods, "ops": ops,
                       "color_group": bool(sc.get("color_group")),
                       "canvas_w": sc.get("canvas_w"), "pan": sc.get("pan") or [], "cam_start": sc.get("cam_start", 0.0)})
    if not scenes:
        raise RuntimeError("modules plan contains no scenes")

    if str(plan.get("style")) == "fine_ink_flat":
        hand_path = ROOT / "assets" / "real-hand-marker.png"
        if hand_path.is_file():
            style["hand"] = {"path": str(hand_path), "width_frac": 0.30}
    line_detail = str(plan.get("line_detail") or "detailed")
    ink_preview = str(plan.get("ink_preview") or "skeleton")
    engine.prepare_scenes(scenes, style, W=W, H=H, speed=float(plan.get("speed", 1400.0)), detail=line_detail, ink_preview=ink_preview)
    for o in engine.check_overlaps(scenes):
        print(f"OVERLAP scene={o['scene']} {o['i']}-{o['j']} x{o['ox']} y{o['oy']}", flush=True)
    engine.render_video(
        scenes,
        args.output,
        audio_path=plan.get("audio") if plan.get("audio") else None,
        style=style,
        W=W,
        H=H,
        FPS=FPS,
        lead=float(plan.get("lead", 0.0)),
        gap=float(plan.get("gap", 0.0)),
        tail=float(plan.get("tail", 0.0)),
        crf=int(plan.get("crf", 20)),
        transitions=plan.get("transitions"),
    )
    print(f"OUTPUT={args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
