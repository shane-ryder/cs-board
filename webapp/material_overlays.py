"""Job-level material overlays (real photos + reaction memes).

A job may contain ``materials_overlay.json``: a list of spec dicts with

    {"file": "materials/m01.jpg", "kind": "photo|meme", "quote": "<first words of the narration paragraph>"}

The overlay is rendered *into* the job's ``final.mp4`` so every downstream path
(re-render, revoice/换声重制) keeps the real material stickers. Placement is the
right-middle free area, clear of the key title (top) and the subtitles (bottom).
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

SPEC_NAME = "materials_overlay.json"
DONE_NAME = "materials_applied.json"


def _norm(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, timeout=60,
    ).stdout.strip().split(",")
    if len(out) >= 2:
        return int(float(out[0])), int(float(out[1]))
    return 1440, 810


def _probe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(video)],
        capture_output=True, text=True, timeout=60,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def _make_sticker(src: Path, dst: Path, max_w: int, max_h: int) -> tuple[int, int]:
    """Card-styled sticker (white border, rounded corners, soft shadow) on RGBA."""
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    im = Image.open(src)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    else:
        im = im.convert("RGB")
    max_w = max(120, int(max_w))
    max_h = max(120, int(max_h))
    im.thumbnail((max_w, max_h), getattr(Image, "Resampling", Image).LANCZOS)
    w, h = im.size
    pad = 9
    card = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(
        (0, 0, card.width - 1, card.height - 1), radius=10,
        fill=(255, 255, 255, 255), outline=(214, 208, 196, 255), width=1,
    )
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=5, fill=255)
    card.paste(im, (pad, pad), mask)

    blur = 12
    canvas = Image.new("RGBA", (card.width + blur * 2, card.height + blur * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (blur + 5, blur + 8, blur + card.width - 1 + 5, blur + card.height - 1 + 8),
        radius=13, fill=(0, 0, 0, 88),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(7))
    canvas.alpha_composite(shadow)
    canvas.alpha_composite(card, (blur, blur))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst)
    return canvas.size


def _paragraph_starts(job_dir: Path, scenes: list[dict[str, Any]], quotes: list[str]) -> list[float | None]:
    """Estimate the time each paragraph quote starts, from scene text + durations."""
    parts = [_norm(str(sc.get("text") or "")) for sc in scenes]
    char_starts = []
    pos = 0
    for part in parts:
        char_starts.append(pos)
        pos += len(part) + 1
    joined = " ".join(parts)
    times = []
    t = 0.0
    for sc in scenes:
        times.append(t)
        t += float(sc.get("duration_ms") or 0) / 1000.0

    out: list[float | None] = []
    cursor = 0
    for quote in quotes:
        q = _norm(quote)
        if not q:
            out.append(None)
            continue
        idx = joined.find(q[:160], cursor)
        if idx < 0:
            idx = joined.find(" ".join(q.split()[:6]), cursor)
        if idx < 0:
            idx = joined.find(" ".join(q.split()[:6]))
        if idx < 0:
            out.append(None)
            continue
        cursor = max(cursor, idx + 1)
        scene_idx = 0
        for i in range(len(parts)):
            if char_starts[i] <= idx < char_starts[i] + len(parts[i]) + 1:
                scene_idx = i
                break
        offset = max(0, idx - char_starts[scene_idx])
        frac = offset / max(1, len(parts[scene_idx]))
        dur = max(0.0, float(scenes[scene_idx].get("duration_ms") or 0) / 1000.0)
        out.append(times[scene_idx] + frac * dur)
    return out


def apply_material_overlays(job_id_or_dir: str | Path, force: bool = False) -> list[dict[str, Any]]:
    job_dir = Path(job_id_or_dir)
    spec_path = job_dir / SPEC_NAME
    done_path = job_dir / DONE_NAME
    if done_path.is_file() and not force:
        try:
            return list(json.loads(done_path.read_text(encoding="utf-8")).get("applied") or [])
        except (OSError, json.JSONDecodeError):
            pass
    if not spec_path.is_file():
        return []
    video = job_dir / "final.mp4"
    plan_path = job_dir / "plan.json"
    if not (video.is_file() and plan_path.is_file()):
        return []
    try:
        specs = json.loads(spec_path.read_text(encoding="utf-8"))
        scenes = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(specs, list) or not specs or not isinstance(scenes, list):
        done_path.write_text(json.dumps({"applied": [], "applied_at": time.time()}, ensure_ascii=False), encoding="utf-8")
        return []

    specs = [s for s in specs if isinstance(s, dict)]
    specs.sort(key=lambda s: int(s.get("para") or 0))
    starts = _paragraph_starts(job_dir, scenes, [str(s.get("quote") or "") for s in specs])
    duration = _probe_duration(video)
    width, height = _probe_size(video)
    max_w = int(width * 0.275) - 18 - 24
    max_h = int(height * 0.42) - 18 - 24
    margin_x = int(width * 0.035)
    top_y = int(height * 0.20)

    overlays: list[dict[str, Any]] = []
    applied_meta: list[dict[str, Any]] = []
    for i, (spec, para_start) in enumerate(zip(specs, starts)):
        if para_start is None:
            continue
        src = job_dir / str(spec.get("file") or "")
        if not src.is_file():
            continue
        sticker = job_dir / "materials" / f"overlay_{i}.png"
        try:
            card_w, card_h = _make_sticker(src, sticker, max_w, max_h)
        except Exception:  # noqa: BLE001
            continue
        next_start = duration
        for other in starts:
            if other is not None and other > para_start + 0.5:
                next_start = min(next_start, other)
        start = para_start + 0.35
        end = min(start + 5.0, next_start - 0.25, duration - 0.2)
        if end - start < 1.0:
            continue
        use_hand = bool(spec.get("use_hand"))
        overlays.append({"image": str(sticker), "start": round(start, 3), "end": round(end, 3),
                         "use_hand": use_hand, "cw": int(card_w), "ch": int(card_h)})
        applied_meta.append({
            "file": str(spec.get("file") or ""), "kind": spec.get("kind") or "photo",
            "need": spec.get("need") or "", "title": spec.get("title") or "",
            "source_url": spec.get("source_url") or "", "license": spec.get("license") or "",
            "para": spec.get("para"), "start": round(start, 3), "end": round(end, 3),
            "use_hand": use_hand,
        })
    if overlays:
        tmp = job_dir / "final.materials.tmp.mp4"
        hand_path = Path(__file__).resolve().parents[1] / "assets" / "real-hand-place.png"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video)]
        sticker_stream: dict[int, int] = {}
        hand_stream: dict[int, int] = {}
        stream_no = 1
        for idx, ov in enumerate(overlays, start=1):
            cmd += ["-i", ov["image"]]
            sticker_stream[idx] = stream_no
            stream_no += 1
            if ov.get("use_hand") and hand_path.is_file():
                cmd += ["-i", str(hand_path)]
                hand_stream[idx] = stream_no
                stream_no += 1
        hand_w = int(width * 0.26)
        if hand_path.is_file():
            from PIL import Image as _PILImage
            hs = _PILImage.open(hand_path).size
            hand_h = int(round(hand_w * hs[1] / max(1, hs[0])))
        else:
            hand_h = hand_w
        slide = int(width * 0.125)
        exit_x = int(width * 0.20)
        exit_y = int(height * 0.18)
        chains: list[str] = []
        prev = "0:v"
        step = 0
        for i_ov, ov in enumerate(overlays):
            idx = i_ov + 1
            xb = width - int(ov["cw"]) - margin_x
            yb = top_y
            s_t = float(ov["start"])
            e_t = float(ov["end"])
            if ov.get("use_hand") and idx in hand_stream:
                s2 = s_t + 0.45
                step += 1
                lab = f"v{step}"
                chains.append(
                    f"[{prev}][{sticker_stream[idx]}:v]overlay="
                    f"x='if(lt(t,{s2:.3f}),{xb}+{slide}*(1-(t-{s_t:.3f})/0.45),{xb})':"
                    f"y={yb}:enable='between(t,{s_t:.3f},{e_t:.3f})':eval=frame[{lab}]"
                )
                prev = lab
                hx = xb + int(ov["cw"]) - int(hand_w * 0.30)
                hy = yb - int(hand_h * 0.15)
                s3 = s_t + 0.95
                s4 = s_t + 1.45
                step += 1
                lab2 = f"v{step}"
                chains.append(
                    f"[{prev}][{hand_stream[idx]}:v]overlay="
                    f"x='if(lt(t,{s3:.3f}),{hx}+{slide}*(1-(t-{s_t:.3f})/0.45),{hx}+{exit_x}*((t-{s3:.3f})/0.5))':"
                    f"y='if(lt(t,{s3:.3f}),{hy},{hy}+{exit_y}*((t-{s3:.3f})/0.5))':"
                    f"enable='between(t,{s_t:.3f},{s4:.3f})':eval=frame[{lab2}]"
                )
                prev = lab2
            else:
                step += 1
                lab = f"v{step}"
                chains.append(
                    f"[{prev}][{sticker_stream[idx]}:v]overlay=x={xb}:y={yb}:"
                    f"enable='between(t,{s_t:.3f},{e_t:.3f})':eval=frame[{lab}]"
                )
                prev = lab
        cmd += [
            "-filter_complex", ";".join(chains),
            "-map", f"[{prev}]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", str(tmp),
        ]
        subprocess.run(cmd, check=True, timeout=7200)
        tmp.replace(video)
    done_path.write_text(json.dumps(
        {"applied": applied_meta, "applied_at": time.time()}, ensure_ascii=False, indent=1,
    ), encoding="utf-8")
    return applied_meta
