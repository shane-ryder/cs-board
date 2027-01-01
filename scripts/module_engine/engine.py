#!/usr/bin/env python3
"""Core engine: asset prep (skeleton strokes + bold ink + colour), scene rendering, ffmpeg export."""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DEFAULT_FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


class FontBook:
    def __init__(self, bold_path=DEFAULT_FONT_BOLD, reg_path=DEFAULT_FONT_REG, index=2):
        self.paths = {True: bold_path, False: reg_path}
        self.index = index
        self._cache = {}

    def get(self, size, bold=True):
        key = (size, bold)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.paths[bool(bold)], size, index=self.index)
        return self._cache[key]


# ---------------------------------------------------------------- morphology / skeleton
def dilate(mask, iters=1):
    m = mask
    for _ in range(iters):
        P = np.pad(m, 1)
        m = (P[:-2, 1:-1] | P[:-2, 2:] | P[1:-1, 2:] | P[2:, 2:] | P[2:, 1:-1] |
             P[2:, :-2] | P[1:-1, :-2] | P[:-2, :-2] | m)
    return m


def thin(mask, max_iters=30):
    img = mask.astype(np.uint8).copy()
    changed = True
    it = 0
    while changed and it < max_iters:
        changed = False
        it += 1
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                cond = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if cond.any():
                img[cond] = 0
                changed = True
    return img.astype(bool)


def trace_trails(skel):
    """Skeleton pixels → ordered list of trails (list of (y,x)); greedy nearest-endpoint ordering."""
    ys, xs = np.nonzero(skel)
    pts = set(zip(ys.tolist(), xs.tolist()))

    def nbrs(p):
        y, x = p
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pts:
                    out.append(q)
        return out

    deg = {p: len(nbrs(p)) for p in pts}
    visited = set()
    trails = []

    def walk(start):
        tr = [start]
        cur = start
        while True:
            cand = [q for q in nbrs(cur) if frozenset((cur, q)) not in visited]
            if not cand:
                break
            if len(cand) > 1 and len(tr) >= 2:
                py, px = tr[-2]
                dy, dx = cur[0] - py, cur[1] - px
                cand.sort(key=lambda q: -((q[0] - cur[0]) * dy + (q[1] - cur[1]) * dx))
            nxt = cand[0]
            visited.add(frozenset((cur, nxt)))
            tr.append(nxt)
            cur = nxt
        return tr

    eps = sorted([p for p in pts if deg[p] == 1], key=lambda p: (p[0], p[1]))
    for p in eps:
        if any(frozenset((p, q)) not in visited for q in nbrs(p)):
            t = walk(p)
            if len(t) > 3:
                trails.append(t)
    rest = sorted(pts, key=lambda p: (p[0], p[1]))
    for p in rest:
        if any(frozenset((p, q)) not in visited for q in nbrs(p)):
            t = walk(p)
            if len(t) > 3:
                trails.append(t)
    ordered = []
    remaining = trails[:]
    cur = (0, 0)
    while remaining:
        bi, bd, rev = 0, 1e18, False
        for i, tr in enumerate(remaining):
            d0 = (tr[0][0] - cur[0]) ** 2 + (tr[0][1] - cur[1]) ** 2
            d1 = (tr[-1][0] - cur[0]) ** 2 + (tr[-1][1] - cur[1]) ** 2
            if d0 < bd:
                bi, bd, rev = i, d0, False
            if d1 < bd:
                bi, bd, rev = i, d1, True
        tr = remaining.pop(bi)
        if rev:
            tr = tr[::-1]
        ordered.append(tr)
        cur = tr[-1]
    segs = []
    for tr in ordered:
        p = np.array(tr, dtype=np.float32)
        d = np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        segs.append({"p": p, "cum": cum, "len": float(cum[-1])})
    return segs


def _group_trails_by_object(trails, fg_mask, tw, th, per_cluster_limit=None):
    """Group strokes by object (connected foreground blobs) and finish ONE object completely
    before starting the next. Cluster order is by visual weight (total stroke length, largest
    first) — no top-bottom / left-right rule; stroke order inside a cluster stays natural.
    The detail limit is applied per object cluster (not globally) so one object isn't left
    half-traced while the next starts."""
    if not trails:
        return trails
    try:
        fg = fg_mask.astype(np.uint8)
        k = 3 if min(tw, th) >= 160 else 2
        dil = cv2.dilate(fg, np.ones((k, k), np.uint8))
        n, lab = cv2.connectedComponents(dil)
        if n <= 1:
            groups = {0: trails}
        else:
            hh, ww = lab.shape[:2]
            groups = {}
            for tr in trails:
                p = tr["p"]
                step = max(1, len(p) // 9)
                votes: dict[int, int] = {}
                for q in p[::step]:
                    yy = min(max(int(round(float(q[0]))), 0), hh - 1)
                    xx = min(max(int(round(float(q[1]))), 0), ww - 1)
                    cid = int(lab[yy, xx])
                    if cid > 0:
                        votes[cid] = votes.get(cid, 0) + 1
                cid = max(votes, key=votes.get) if votes else 0
                groups.setdefault(cid, []).append(tr)
        pos = {id(t): i for i, t in enumerate(trails)}
        comps = []
        for cid, ts in groups.items():
            if per_cluster_limit is not None and len(ts) > per_cluster_limit:
                chosen = sorted(ts, key=lambda t: -t["len"])[:per_cluster_limit]
                chosen.sort(key=lambda t: pos[id(t)])
                ts_use = chosen
            else:
                ts_use = sorted(ts, key=lambda t: pos[id(t)])
            weight = float(sum(t["len"] for t in ts_use))
            comps.append((-weight, cid, ts_use))
        comps.sort()
        ordered = []
        for _, _, ts in comps:
            ordered.extend(ts)
        # User 2026-12-19: follow the reference's pen order — scan left→right, top→bottom
        # across the whole illustration (row bands) instead of finishing one whole outline
        # before moving on.  y/x in trail points are (row, col) of the element crop.
        band = max(8.0, th * 0.085)

        def _scan_key(tr: dict) -> tuple:
            pts = tr.get("p")
            if pts is None or len(pts) == 0:
                return (9999, 9999)
            ys = [float(q[0]) for q in pts]
            xs = [float(q[1]) for q in pts]
            return (int(min(ys) // band), float(min(xs)), float(min(ys)))

        ordered.sort(key=_scan_key)
        return ordered
    except Exception:
        return trails


def _silhouette_trails(fg_mask, tw, th):
    """Minimal outline strokes for the DRAWING stage only: one simplified closed silhouette
    polyline per foreground object, biggest first. The final colour frame is untouched."""
    fg = (fg_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs = []
    min_area = max(20.0, float(fg_mask.size) * 0.0025)
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        peri = cv2.arcLength(c, True)
        if peri < 24:
            continue
        eps = max(0.8, min(3.0, peri * 0.006))
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float32)
        if len(ap) < 3:
            continue
        # densify each edge to 1px steps so the reveal can draw continuous strokes (no dots)
        dense = []
        n_ap = len(ap)
        for i in range(n_ap):
            a = ap[i]
            b = ap[(i + 1) % n_ap]
            seg_n = max(1, int(round(float(np.linalg.norm(b - a)))))
            for t in np.linspace(0.0, 1.0, seg_n, endpoint=False):
                dense.append(a + (b - a) * float(t))
        dense.append(ap[0])
        ap_d = np.array(dense, dtype=np.float32)
        p = np.stack([ap_d[:, 1], ap_d[:, 0]], axis=1)  # (y, x)
        d = np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        segs.append({"p": p, "cum": cum, "len": float(cum[-1])})
    segs.sort(key=lambda s: -s["len"])
    return segs[:8]


# ---------------------------------------------------------------- asset prep
_PROC = {}


def _foreground_mask(a):
    """Foreground mask: chroma-key from corners, keep enclosed interior, drop tiny specks."""
    h, w = a.shape[:2]
    m = max(4, min(h, w) // 40)
    bg = np.median(np.concatenate([a[:m, :m].reshape(-1, 3), a[:m, -m:].reshape(-1, 3),
                                   a[-m:, :m].reshape(-1, 3), a[-m:, -m:].reshape(-1, 3)]), axis=0)
    fg = np.sqrt(((a - bg) ** 2).sum(axis=2)) > 42
    # fill enclosed background-colored holes (white shirt inside a black outline etc.)
    inv = (~fg).astype(np.uint8)
    ff = inv.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)] + [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]
    for pt in seeds:
        if ff[pt[1], pt[0]] == 1:
            cv2.floodFill(ff, mask, pt, 2)
    fg = ff != 2
    # drop tiny specks
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    if nlab > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros(nlab, dtype=bool)
        keep[1:] = areas >= max(16, areas.max() * 0.015)
        fg = keep[labels]
    return fg


LINE_LIMITS = {"light": 30, "standard": 52, "detailed": 96, "full": None}
BASIC_LIMITS = {"light": 36, "standard": 52, "detailed": 90, "full": None}


def prep_asset(path, width, style, detail="detailed", line_weight=1, ink_preview="skeleton"):
    """Load one illustration → cropped/scaled colour crop, bold ink mask, stroke trails, final colour frame.

    Renders as a transparent-like module: only foreground pixels (fg mask) are composited,
    so element images generated on their own plain background leave no rectangle on the page.
    `detail` = light/standard/detailed/full limits how many of the longest skeleton trails are drawn
    (fewer strokes = calmer, less dense pen movement).
    `line_weight`: 0 = fine (1px draw), 1 = normal (current), 2 = bold (thicker ink + slightly thicker final outlines).
    """
    ink_mode = str(style.get("ink_mode") or "dark_on_light")
    bold_dilate = int(style["line"].get("bold_dilate", 2))
    detail = detail if detail in LINE_LIMITS else "detailed"
    lw = max(0, min(2, int(round(float(line_weight)))))
    key = (str(path), int(width), bold_dilate, tuple(style["palette"]["ink"]), ink_mode, detail, lw, str(ink_preview))
    if key in _PROC:
        return _PROC[key]
    raw = Image.open(path)
    has_alpha = raw.mode in ("RGBA", "LA")
    im = raw.convert("RGB")
    a = np.asarray(im).astype(np.float32)
    if has_alpha:
        alpha = np.asarray(raw.convert("RGBA"))[..., 3]
        fg = alpha > 96 if alpha.min() < 240 else _foreground_mask(a)
    else:
        fg = _foreground_mask(a)
    ys, xs = np.where(fg)
    if len(xs) == 0:
        raise RuntimeError(f"module image has no foreground: {path}")
    x0, x1 = max(0, xs.min() - 4), min(im.width - 1, xs.max() + 4)
    y0, y1 = max(0, ys.min() - 4), min(im.height - 1, ys.max() + 4)
    tw = max(8, int(width))
    th = max(8, int(round(tw * (y1 - y0 + 1) / max(1, (x1 - x0 + 1)))))
    crop = im.crop((x0, y0, x1 + 1, y1 + 1)).resize((tw, th), Image.LANCZOS)
    mask_im = Image.fromarray((fg[y0:y1 + 1, x0:x1 + 1] * 255).astype(np.uint8)).resize((tw, th), Image.BILINEAR)
    fg_s = np.asarray(mask_im) > 100
    carr = np.asarray(crop).astype(np.float32)
    lum = 0.299 * carr[..., 0] + 0.587 * carr[..., 1] + 0.114 * carr[..., 2]
    if ink_mode == "light_on_dark":
        marks = (lum > 120) & fg_s
    else:
        marks = (lum < 150) & fg_s
    # keep only outline-like marks: strip thick dark/bright interiors (solid fills, big shadows)
    # so filled areas stay their original light colour instead of being inked solid black.
    marks_u8 = marks.astype(np.uint8)
    core = cv2.erode(marks_u8, np.ones((5, 5), np.uint8)) > 0
    line_bool = marks & ~core
    # bridge anti-aliased micro-gaps so the traced skeleton stays one continuous stroke (no dashes)
    line_bool = dilate(line_bool, 1)
    skel = thin(line_bool)
    if skel.sum() < 50:
        skel = thin(dilate(line_bool, 1))
    trails = trace_trails(skel)
    if str(ink_preview) == "silhouette":
        # drawing stage: minimal object silhouettes only; final colour frame stays detailed
        trails = _silhouette_trails(fg_s, tw, th)
    elif str(ink_preview) == "basic":
        # drawing stage: basic internal strokes (eyes/nose/windows) but capped per object;
        # clothing folds etc. reduced by the element prompt; final colour frame stays original
        trails = _group_trails_by_object(trails, fg_s, tw, th, BASIC_LIMITS.get(detail))
    else:
        # cluster-by-cluster: finish one object (per-object detail budget) before the next
        trails = _group_trails_by_object(trails, fg_s, tw, th, LINE_LIMITS.get(detail))
    total_len = sum(s["len"] for s in trails)
    bold = dilate(line_bool, bold_dilate) & fg_s
    ink = tuple(style["palette"]["ink"])
    color = np.clip(carr, 0, 255).astype(np.uint8)
    final = color.copy()
    if bold_dilate > 0:
        # only thicken the outline in the final colour frame when the style asks for a bold ink look;
        # fine-line styles keep the original thin anti-aliased line weight after colouring.
        final[bold] = np.array(ink, dtype=np.uint8)
    elif lw >= 2:
        # context-driven bold weight: thicken only outline strokes by ~1px, keep fills / skin / colours intact
        stroke = (marks & ~core)
        thick = dilate(stroke, 1) & fg_s
        final[thick] = np.array(ink, dtype=np.uint8)
    base_draw = int(style.get("line", {}).get("draw_dilate", 1))
    # fine/normal both draw with the normal pen width; only bold adds a thicker ink stroke
    draw_di = base_draw if lw <= 1 else base_draw + (lw - 1)
    d = {"key": str(path), "w": tw, "h": th, "trails": trails, "total_len": total_len,
         "bold": bold, "final": final, "fg": fg_s, "line_weight": lw, "draw_dilate": draw_di}
    _PROC[key] = d
    return d


# ---------------------------------------------------------------- scene prep / timing
def _reorder_person_trails(trails, a):
    """User 2026-12-19: for people, finish the whole FACE/HEAD first (top-center zone),
    then draw the body column by column from the LEFT side (not one lone outline trail)."""
    if not trails:
        return trails
    tw, th = int(a.get("w") or 1), int(a.get("h") or 1)

    def bbox(tr):
        pts = tr.get("p")
        if pts is None:
            pts = []
        ys = [float(q[0]) for q in pts]
        xs = [float(q[1]) for q in pts]
        if not ys:
            return 0.0, 0.0, 0.0, 0.0
        return min(ys), max(ys), min(xs), max(xs)

    head, body = [], []
    for tr in trails:
        y0, y1, x0, x1 = bbox(tr)
        cy = (y0 + y1) / 2.0
        cx = (x0 + x1) / 2.0
        if cy < th * 0.36 and 0.18 * tw <= cx <= 0.86 * tw:
            head.append(tr)
        else:
            body.append(tr)
    yband = max(6.0, th * 0.055)
    head.sort(key=lambda tr: (int(bbox(tr)[0] // yband), bbox(tr)[2]))
    xband = max(8.0, tw * 0.075)
    body.sort(key=lambda tr: (int(bbox(tr)[2] // xband), bbox(tr)[0]))
    return head + body


def prepare_scenes(scenes, style, W=1920, H=1080, speed=1400.0, min_draw=1.2, max_draw=6.0, detail="detailed", ink_preview="skeleton"):
    """scenes: list of {dur, mods: [(path,cx,cy,w,start[,maxdraw])], ops: [...]} → adds `prepared`."""
    for sc in scenes:
        d = sc["dur"]
        canvas_w = int(round(float(sc.get("canvas_w") or W)))
        mods = []
        for tup in sc["mods"]:
            path, cx, cy, w, start = tup[:5]
            maxdraw = tup[5] if len(tup) > 5 else None
            lw = tup[6] if len(tup) > 6 else 1
            is_person = bool(tup[7]) if len(tup) > 7 else False
            appear_mode = str(tup[8]) if len(tup) > 8 else "draw"
            a = prep_asset(path, w, style, detail, lw, ink_preview)
            if is_person:
                reordered = _reorder_person_trails(a["trails"], a)
                if reordered is not a["trails"]:
                    a = dict(a)
                    a["trails"] = reordered
                    a["total_len"] = sum(t["len"] for t in reordered)
            max_h, max_w = int(H * 0.86), int(W * 0.9)
            if a["h"] > max_h or a["w"] > max_w:
                scale = min(max_h / a["h"], max_w / a["w"])
                a = prep_asset(path, max(20, int(a["w"] * scale)), style, detail, lw, ink_preview)
            ox = int(round(cx - a["w"] / 2))
            oy = int(round(cy - a["h"] / 2))
            ox = max(0, min(max(W, canvas_w) - a["w"], ox))
            oy = max(0, min(H - a["h"], oy))
            total = a["total_len"]
            draw_dur = max(min_draw, min(max_draw, total / speed))
            if maxdraw is not None:
                draw_dur = max(0.9, min(draw_dur, float(maxdraw)))
            t0 = float(start)
            t_bold = t0 + draw_dur
            # no bold-ink hold: fine line drawing goes straight to the coloured frame
            t_col = t_bold
            if t_col > d - 0.4:
                avail = max(0.5, d - 0.4 - t0 - 0.25)
                draw_dur = max(0.5, min(draw_dur, avail))
                t_bold = t0 + draw_dur
                t_col = t_bold
            mods.append({"a": a, "ox": ox, "oy": oy, "t0": t0, "draw": draw_dur,
                         "t_bold": t_bold, "t_col": t_col, "mode": appear_mode,
                         "draw_dilate": a.get("draw_dilate", 1), "line_weight": a.get("line_weight", 1)})
        sc["prepared"] = mods
        if sc.get("color_group") and mods:
            sc["group_color_time"] = min(max(0.2, d - 0.04), max(m["t_bold"] for m in mods) + 0.32)
    return scenes


def check_overlaps(scenes):
    """Return list of overlapping module bbox pairs (per scene)."""
    out = []
    for sc in scenes:
        boxes = [(m["ox"], m["oy"], m["ox"] + m["a"]["w"], m["oy"] + m["a"]["h"])
                 for m in sc.get("prepared", [])]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ox = min(a[2], b[2]) - max(a[0], b[0])
                oy = min(a[3], b[3]) - max(a[1], b[1])
                if ox > 0 and oy > 0:
                    out.append({"scene": sc.get("sid", "?"), "i": i, "j": j, "ox": ox, "oy": oy})
    return out


def timeline(scenes, lead=0.4, gap=0.5, tail=1.0):
    starts = []
    cur = lead
    for sc in scenes:
        starts.append(cur)
        cur += sc["dur"] + gap
    total = starts[-1] + scenes[-1]["dur"] + tail
    return starts, total


# ---------------------------------------------------------------- frame rendering
_BASE_CACHE = {}


def base_frame(style, W=1920, H=1080):
    key = (style.get("id"), W, H, tuple(style["palette"]["bg"]))
    if key not in _BASE_CACHE:
        arr = np.empty((H, W, 3), dtype=np.uint8)
        arr[:] = tuple(style["palette"]["bg"])
        _BASE_CACHE[key] = arr
    return _BASE_CACHE[key]


def partial_line_layer(a, L):
    h, w = a["h"], a["w"]
    ll = np.zeros((h, w), dtype=bool)
    acc = 0.0
    tip = None
    for s in a["trails"]:
        if L <= acc:
            break
        rem = L - acc
        p = s["p"]
        if rem >= s["len"]:
            part = p
        else:
            cum = s["cum"]
            idx = int(np.searchsorted(cum, rem))
            idx = min(max(idx, 1), len(p) - 1)
            fr = (rem - cum[idx - 1]) / max(1e-9, cum[idx] - cum[idx - 1])
            q = p[idx - 1] + (p[idx] - p[idx - 1]) * fr
            part = np.vstack([p[:idx], q[None, :]])
            tip = (float(part[-1, 1]), float(part[-1, 0]))
        yi = part[:, 0].astype(int)
        xi = part[:, 1].astype(int)
        ok = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
        ll[yi[ok], xi[ok]] = True
        acc += s["len"]
    return ll, tip


def draw_pen(img, x, y, pen):
    d = ImageDraw.Draw(img)
    ang = math.radians(-58)
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux

    def corner(t, w, side):
        return (x + ux * t + nx * w * side, y + uy * t + ny * w * side)

    def quad(t0, t1, w):
        return [corner(t0, w, 1), corner(t1, w, 1), corner(t1, w, -1), corner(t0, w, -1)]

    pc = tuple(pen.get("outline", (30, 41, 55)))
    pb = tuple(pen.get("body", (255, 255, 255)))
    pband = tuple(pen.get("band", (226, 110, 30)))
    d.polygon([(x, y), corner(11, 3.5, 1), corner(11, 3.5, -1)], fill=pc)
    q = quad(10, 74, 5)
    d.polygon(q, fill=pb)
    d.line(q + [q[0]], fill=pc, width=3, joint="curve")
    q2 = quad(11, 28, 5)
    d.polygon(q2, fill=pband)
    d.line([q2[0], q2[1]], fill=pc, width=2)
    d.line([q2[2], q2[3]], fill=pc, width=2)
    d.line([q2[3], q2[0]], fill=pc, width=2)
    q3 = quad(70, 76, 6)
    d.polygon(q3, fill=pc)


def _camera_x_at(sc, lt):
    """Camera left-x along an optional long canvas; pan keyframes ease smoothly."""
    x = float(sc.get("cam_start", 0.0) or 0.0)
    for p in sc.get("pan") or []:
        if not isinstance(p, dict):
            continue
        t0 = float(p.get("t", 0.0))
        dur = max(0.05, float(p.get("dur", 0.75)))
        tx = float(p.get("x", x))
        if lt >= t0 + dur:
            x = tx
            continue
        if lt > t0:
            q = (lt - t0) / dur
            e = q * q * (3.0 - 2.0 * q)
            x = x + (tx - x) * e
        break
    return x


_HAND_CACHE: dict = {}


def _hand_image(hand: dict, W: int):
    """Load the realistic hand+marker PNG, scale by canvas width, and locate its nib tip."""
    key = (str(hand.get("path")), round(float(hand.get("width_frac", 0.30)), 4), int(W))
    if key not in _HAND_CACHE:
        him = Image.open(str(hand["path"])).convert("RGBA")
        tw = max(40, int(round(float(hand.get("width_frac", 0.30)) * W)))
        th = max(1, int(round(tw * him.height / max(1, him.width))))
        him = him.resize((tw, th), Image.LANCZOS)
        aa = np.asarray(him)[:, :, 3]
        ys, xs = np.where(aa > 60)
        if len(xs):
            i = int(np.argmin(xs.astype(np.int32) + ys.astype(np.int32)))
            tipx, tipy = int(xs[i]), int(ys[i])
        else:
            tipx, tipy = 0, 0
        if isinstance(hand.get("tip"), (list, tuple)) and len(hand["tip"]) == 2:
            tipx, tipy = int(hand["tip"][0]), int(hand["tip"][1])
        _HAND_CACHE[key] = (him, tipx, tipy)
    return _HAND_CACHE[key]


_WRITE_FONTS: dict = {}
_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets")


def _write_font(size):
    size = int(size)
    if size not in _WRITE_FONTS:
        try:
            _WRITE_FONTS[size] = ImageFont.truetype(
                os.path.join(_ASSETS_DIR, "fonts", "PermanentMarker-Regular.ttf"), size)
        except Exception:
            _WRITE_FONTS[size] = ImageFont.truetype(DEFAULT_FONT_BOLD, size)
    return _WRITE_FONTS[size]



def render_scene_frame(sc, lt, style, fonts, W=1920, H=1080):
    """Render one frame of a prepared scene at local time `lt` (seconds).

    Presentation modes per element (user 2026-12-19, varied like the reference):
      draw  — realistic hand with marker traces the ink, then colour snap (default)
      plain — element appears directly (instant, full colour)
      fade  — element fades in over ~0.5 s
    Text ops with "write": true are written with the marker hand + handwriting font.
    """
    canvas_w = max(int(W), int(round(float(sc.get("canvas_w") or W))))
    out = base_frame(style, canvas_w, H).copy()
    ink = tuple(style["palette"]["ink"])
    ink_np = np.array(ink, dtype=np.uint8)
    bg = tuple(style["palette"]["bg"])
    line = style.get("line", {})
    pen = None
    for m in sc["prepared"]:
        if lt < m["t0"]:
            continue
        a = m["a"]
        ox, oy = m["ox"], m["oy"]
        h, w = a["h"], a["w"]
        fg = a["fg"]
        sub = out[oy:oy + h, ox:ox + w]
        mode = str(m.get("mode") or "draw")
        if mode == "plain":
            sub[fg] = a["final"][fg]
            continue
        if mode == "fade":
            dur = max(0.25, float(m.get("fade_dur") or 0.55))
            q = min(1.0, max(0.0, (lt - m["t0"]) / dur))
            if q >= 1.0:
                sub[fg] = a["final"][fg]
            else:
                blend = sub.astype(np.float32) * (1.0 - q) + a["final"].astype(np.float32) * q
                sub[fg] = blend[fg].astype(np.uint8)
            continue
        col_t = sc.get("group_color_time") or m["t_col"]
        if lt < m["t_bold"]:
            p = (lt - m["t0"]) / m["draw"]
            ll, tip = partial_line_layer(a, a["total_len"] * min(1.0, max(0.0, p)))
            draw_di = int(m.get("draw_dilate", line.get("draw_dilate", 1)))
            vis = dilate(ll, draw_di) & fg
            sub[vis] = ink_np
            if tip is not None and p < 1.0:
                pen = (ox + tip[0], oy + tip[1])
        elif lt < col_t:
            sub[a["bold"]] = ink_np
        else:
            sub[fg] = a["final"][fg]
    cam_x = int(round(_camera_x_at(sc, lt)))
    cam_x = max(0, min(canvas_w - W, cam_x))
    img = Image.fromarray(out)
    if canvas_w > W or cam_x > 0:
        img = img.crop((cam_x, 0, cam_x + W, H))
    d = ImageDraw.Draw(img)
    write_pen = None
    for op in sc.get("ops", []):
        if op["kind"] == "box" and lt >= op["t"]:
            d.rectangle([op["x0"], op["y0"], op["x1"], op["y1"]],
                        fill=op["fill"], outline=op["outline"], width=5)
        elif op["kind"] == "text" and lt >= op["t0"]:
            s_full = op["s"]
            if op.get("write"):
                fr = min(1.0, (lt - op["t0"]) / max(0.2, op["t1"] - op["t0"]))
                n = max(1, int(round(len(s_full) * fr)))
                s_part = s_full[:n]
                font = _write_font(op["size"])
                d.text((op["x"], op["y"]), s_part, font=font, fill=tuple(op["color"]), anchor=op["anchor"])
                if fr < 1.0:
                    total_w = font.getlength(s_full)
                    part_w = font.getlength(s_part)
                    x0 = op["x"] - total_w / 2.0 if op["anchor"] == "mm" else op["x"]
                    write_pen = (x0 + part_w, op["y"] + op["size"] * 0.28)
            else:
                s_part = s_full
                if not op.get("instant"):
                    fr = min(1.0, (lt - op["t0"]) / max(1e-6, op["t1"] - op["t0"]))
                    s_part = s_part[:int(round(len(s_part) * fr))]
                    if not s_part:
                        continue
                d.text((op["x"], op["y"]), s_part, font=fonts.get(op["size"], op["bold"]),
                       fill=tuple(op["color"]), anchor=op["anchor"])
    hand = style.get("hand")
    if write_pen is not None:
        if isinstance(hand, dict) and hand.get("path"):
            him2, tipx, tipy = _hand_image(hand, W)
            img.paste(him2, (int(round(write_pen[0] - tipx)), int(round(write_pen[1] - tipy))), him2)
        else:
            draw_pen(img, write_pen[0], write_pen[1], style["pen"])
    elif pen is not None:
        if isinstance(hand, dict) and hand.get("path"):
            him, tipx, tipy = _hand_image(hand, W)
            img.paste(him, (int(round(pen[0] - cam_x - tipx)), int(round(pen[1] - tipy))), him)
        else:
            draw_pen(img, pen[0] - cam_x, pen[1], style["pen"])
    return img


# ---------------------------------------------------------------- usage helpers
def read_wav_dur(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def make_text_ops(ops, s, x, y, size, t0, t1=None, color=(30, 41, 55), bold=True,
                  anchor="mm", instant=False):
    """Helper to append a text op (does not mutate external state)."""
    if t1 is None:
        t1 = t0
    ops.append({"kind": "text", "s": s, "x": x, "y": y, "size": size, "color": color,
                "bold": bold, "anchor": anchor, "t0": float(t0),
                "t1": float(max(t0 + 0.05, t1)), "instant": instant})


def phrase_time(text, dur, phrase, frac=0.0):
    i = text.find(phrase)
    if i < 0:
        return None
    return dur * (i + frac * len(phrase)) / len(text)


def write_preview_sheets(scenes, out_dir, style, fonts=None, W=1920, H=1080,
                         fractions=(0.55, 0.99), scenes_per_sheet=2, tile=(800, 450)):
    os.makedirs(out_dir, exist_ok=True)
    fonts = fonts or FontBook()
    paths = []
    for base in range(0, len(scenes), scenes_per_sheet):
        tiles = []
        for sc in scenes[base:base + scenes_per_sheet]:
            for frac in fractions:
                im = render_scene_frame(sc, sc["dur"] * frac, style, fonts, W, H)
                tiles.append(im.resize(tile, Image.LANCZOS))
        cols = len(fractions)
        rows = len(scenes[base:base + scenes_per_sheet])
        tw, th = tile
        grid = Image.new("RGB", (tw * cols + 10 * (cols - 1), th * rows + 10 * (rows - 1)), "white")
        for i, im in enumerate(tiles):
            c, r = i % cols, i // cols
            grid.paste(im, (c * (tw + 10), r * (th + 10)))
        p = os.path.join(out_dir, f"sheet_{base // scenes_per_sheet}.jpg")
        grid.save(p, quality=88)
        paths.append(p)
    return paths


def dump_layout(scenes, path):
    data = [{"sid": sc.get("sid"), "dur": sc["dur"],
             "mods": [{"key": os.path.basename(m["a"]["key"]), "ox": m["ox"], "oy": m["oy"],
                       "w": m["a"]["w"], "h": m["a"]["h"], "t0": round(m["t0"], 2),
                       "draw": round(m["draw"], 2), "t_col": round(m["t_col"], 2)}
                      for m in sc["prepared"]]}
            for sc in scenes]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def transition_frame(prev_img, next_img, kind, p, W, H, bg):
    """Compose a transition between final prev frame and live next frame; p in 0..1."""
    p = max(0.0, min(1.0, float(p)))
    kind = str(kind or "fade").lower()
    e = p * p * (3.0 - 2.0 * p)
    if kind in ("fade", "fade_in", "fade_out"):
        return Image.blend(prev_img, next_img, e)
    if kind in ("pan", "camera_pan", "track"):
        # One continuous big whiteboard: slide the camera across the seam so the frame
        # momentarily shows the right part of the previous board + the left part of the next.
        canvas = Image.new("RGB", (W * 2, H), bg)
        canvas.paste(prev_img, (0, 0))
        canvas.paste(next_img, (W, 0))
        x = int(round(e * W))
        return canvas.crop((x, 0, x + W, H))
    base = Image.new("RGB", (W, H), bg)
    if kind in ("zoom_fade", "zoom"):
        z = 1.0 + 0.06 * e
        sw, sh = int(round(W * z)), int(round(H * z))
        pz = prev_img.resize((sw, sh), Image.BILINEAR)
        pz = pz.crop(((sw - W) // 2, (sh - H) // 2, (sw - W) // 2 + W, (sh - H) // 2 + H))
        return Image.blend(pz, next_img, e)
    dx, dy = 0.0, 0.0
    if kind in ("slide_left", "drag_left", "pan_left"):
        dx = -W
        if kind.startswith("drag"):
            dy = -0.05 * H
    elif kind in ("slide_right", "drag_right", "pan_right"):
        dx = W
        if kind.startswith("drag"):
            dy = 0.05 * H
    elif kind in ("slide_up", "drag_up", "pan_up"):
        dy = -H
        if kind.startswith("drag"):
            dx = 0.05 * W
    elif kind in ("slide_down", "drag_down", "pan_down"):
        dy = H
        if kind.startswith("drag"):
            dx = -0.05 * W
    else:
        return Image.blend(prev_img, next_img, e)
    base.paste(prev_img, (int(round(dx * e)), int(round(dy * e))))
    base.paste(next_img, (int(round(-dx * (1.0 - e))), int(round(-dy * (1.0 - e)))))
    return base


def render_video(scenes, out_path, audio_path=None, style=None, fonts=None, W=1920, H=1080, FPS=24,
                 lead=0.4, gap=0.5, tail=1.0, crf=20, log_every=600, transitions=None):
    """Render all prepared scenes to mp4 with ffmpeg (libx264 + optional AAC narration)."""
    if style is None:
        raise ValueError("style is required")
    fonts = fonts or FontBook()
    starts, total = timeline(scenes, lead, gap, tail)
    n = int(round(total * FPS))
    trans = transitions if isinstance(transitions, list) else []
    prev_final_cache = {}
    print(f"total {total:.2f}s frames {n}", flush=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if audio_path:
        cmd += ["-i", str(audio_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-t", f"{total:.2f}", "-movflags", "+faststart", str(out_path)]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-t", f"{total:.2f}", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    si = 0
    base_blank = None
    bg = tuple(style["palette"]["bg"])
    # Hold the previous board's finished frame until the next board's first element
    # actually starts drawing (no empty-board flash between scenes). Audio timing is
    # untouched: the new board simply enters at local time = its first-element start.
    holds: list[float] = []
    for k, sc in enumerate(scenes):
        prepared = sc.get("prepared") or []
        if prepared:
            el_starts = [float(m.get("t0", 0.0)) for m in prepared]
        else:
            el_starts = [float(tup[4]) for tup in (sc.get("mods") or []) if len(tup) > 4]
        first_el = min(el_starts) if el_starts else 0.0
        hold = max(0.0, first_el) if k > 0 else 0.0
        hold = min(hold, max(0.0, float(sc["dur"]) - 0.5))
        holds.append(hold)

    def board_at(k: int, lt: float):
        if lt < 0:
            lt = 0.0
        if lt > scenes[k]["dur"]:
            lt = scenes[k]["dur"]
        return render_scene_frame(scenes[k], lt, style, fonts, W, H)

    for fi in range(n):
        t = fi / FPS
        tr_im = None
        for k in range(len(scenes) - 1):
            tr = trans[k] if k < len(trans) and isinstance(trans[k], dict) else None
            if not tr:
                continue
            tdur = max(0.2, float(tr.get("dur", 0.75)))
            b = starts[k + 1] + holds[k + 1]     # visual switch point of the next board
            a0 = b - tdur * 0.5
            if a0 <= t < b + tdur * 0.5:
                p_frac = (t - a0) / tdur
                prev_im = prev_final_cache.get(k)
                if prev_im is None:
                    prev_im = board_at(k, scenes[k]["dur"])
                    prev_final_cache[k] = prev_im
                nlt = t - starts[k + 1]
                if nlt < holds[k + 1]:
                    nlt = holds[k + 1]
                next_im = board_at(k + 1, min(nlt, scenes[k + 1]["dur"]))
                tr_im = transition_frame(prev_im, next_im, str(tr.get("type") or "fade"), p_frac, W, H, bg)
                break
        if tr_im is not None:
            im = tr_im
        else:
            while si < len(scenes) - 1 and t >= starts[si + 1] + holds[si + 1]:
                si += 1
            vis_start = starts[si] + holds[si]
            if t < vis_start:
                if base_blank is None:
                    base_blank = Image.fromarray(base_frame(style, W, H))
                im = base_blank
            else:
                lt = t - starts[si]
                if lt > scenes[si]["dur"]:
                    lt = scenes[si]["dur"]
                im = render_scene_frame(scenes[si], lt, style, fonts, W, H)
        proc.stdin.write(im.tobytes())
        if log_every and fi % log_every == 0:
            el = time.time() - t0
            print(f"frame {fi}/{n} S{si} t={t:.1f} elapsed {el:.0f}s "
                  f"eta {el / max(1, fi + 1) * (n - fi - 1):.0f}s", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    print("done", rc, size, "elapsed", round(time.time() - t0), flush=True)
    return {"rc": rc, "size": size, "total": total}
