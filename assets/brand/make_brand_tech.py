"""Pocket Take — tech brand kit (dark neon edition).

Palette: deep space navy, electric cyan -> cobalt -> violet gradients, ice white.
Mark: an open-top pocket outline with a neon speech bubble rising out of it.
"""
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
from pathlib import Path

ROOT = Path('/home/hnz/project/cs-board/assets')
OUT = ROOT / 'brand'
F_CHAKRA = str(ROOT / 'fonts' / 'ChakraPetch-Bold.ttf')
F_CHAKRA_M = str(ROOT / 'fonts' / 'ChakraPetch-Medium.ttf')
F_MONO = str(ROOT / 'fonts' / 'SpaceMono-Regular.ttf')
F_MONOB = str(ROOT / 'fonts' / 'SpaceMono-Bold.ttf')

DEEP = (5, 10, 22)
ICE = (234, 246, 255)
CYAN = (86, 238, 255)
BLUE = (70, 118, 255)
VIOLET = (137, 92, 255)
GLOW = (56, 190, 255)


def _q(p0, p1, p2, n=20):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in [i / n for i in range(n + 1)]]


def _bg(w, h, glow_xy=(0.5, 0.48), glow_r=0.62, glow_strength=1.0, grid=True):
    """Deep navy radial background with soft cyan bloom + subtle blueprint grid."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = xx / max(1, w - 1), yy / max(1, h - 1)
    d = np.sqrt(((nx - glow_xy[0]) * 1.25) ** 2 + ((ny - glow_xy[1]) * (h / w) * 1.25) ** 2) / max(1e-4, glow_r)
    t = np.clip(d, 0, 1)[..., None]
    inner = np.array([14, 34, 62], dtype=np.float32)
    outer = np.array(DEEP, dtype=np.float32)
    arr = inner * (1 - t) + outer * t
    # cyan bloom near center
    bloom = np.exp(-((d / 0.55) ** 2)) * glow_strength
    arr = arr + bloom[..., None] * np.array([8, 44, 72], dtype=np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB').convert('RGBA')
    if grid:
        lay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d2 = ImageDraw.Draw(lay)
        step = max(24, int(w / 15))
        for x in range(0, w, step):
            d2.line([(x, 0), (x, h)], fill=(90, 160, 230, 13), width=1)
        for y in range(0, h, step):
            d2.line([(0, y), (w, y)], fill=(90, 160, 230, 13), width=1)
        img = Image.alpha_composite(img, lay)
    return img


def _grad_fill(mask, bbox, colors, horizontal=False, clip=None):
    """RGBA gradient image inside `mask` (L), bbox=(x0,y0,x1,y1) colour span."""
    W, H = mask.size
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
    if horizontal:
        xs = np.linspace(0, 1, max(1, x1 - x0), dtype=np.float32)[None, :].repeat(H, 0)
        t = np.zeros((H, W), dtype=np.float32); t[:, x0:x1] = xs; t[:, :x0] = 0; t[:, x1:] = 1
    else:
        ys = np.linspace(0, 1, max(1, y1 - y0), dtype=np.float32)[:, None].repeat(W, 1)
        t = np.zeros((H, W), dtype=np.float32); t[y0:y1, :] = ys; t[:y0, :] = 0; t[y1:, :] = 1
    t = np.clip(t, 0, 1)
    n = len(colors) - 1
    arr = np.zeros((H, W, 3), dtype=np.float32)
    for i in range(n):
        c0 = np.array(colors[i], dtype=np.float32); c1 = np.array(colors[i + 1], dtype=np.float32)
        a = i / n; b = (i + 1) / n
        tt = np.clip((t - a) / max(1e-6, b - a), 0, 1)
        seg = (tt >= 0) & ((tt < 1) if i < n - 1 else (tt <= 1))
        arr[seg] = c0 + (c1 - c0) * tt[seg][:, None]
    rgba = np.dstack([arr, np.asarray(mask, dtype=np.float32)]).astype(np.uint8)
    return Image.fromarray(rgba, 'RGBA')


def draw_mark(canvas, ox, oy, k, variant='quote', glow=True, glow_scale=1.0):
    """Draw the neon mark (local 1000x1000 box) onto an RGBA canvas. Returns (x0,y0,x1,y1)."""
    W, H = canvas.size
    X = lambda v: ox + v * k
    Y = lambda v: oy + v * k

    # ---- masks -----------------------------------------------------------
    m_pocket = Image.new('L', (W, H), 0)
    mp = ImageDraw.Draw(m_pocket)
    sw = max(1, int(round(54 * k)))                       # pocket stroke width
    # open-top pocket: left side -> bottom corners -> right side, plus top lip
    top_y, bot_y = 388, 858
    path = [(252, top_y), (282, bot_y - 56)] + _q((282, bot_y - 56), (290, bot_y), (368, bot_y))[1:] \
           + _q((632, bot_y), (710, bot_y), (718, bot_y - 56))[1:] + [(748, top_y)]
    P = [(X(a), Y(b)) for a, b in path]
    mp.line(P, fill=255, width=sw, joint='curve')
    for px, py in (P[0], P[-1]):
        r = sw / 2
        mp.ellipse([px - r, py - r, px + r, py + r], fill=255)
    # top lip shoulders (behind the bubble)
    mp.line([(X(252), Y(top_y)), (X(748), Y(top_y))], fill=255, width=max(1, int(round(30 * k))))
    # inner glass fill (very faint) - separate mask
    m_glass = Image.new('L', (W, H), 0)
    mg = ImageDraw.Draw(m_glass)
    gpath = [(X(286), Y(top_y + 20))] + [(X(a), Y(b)) for a, b in path[1:]] + [(X(714), Y(top_y + 20))]
    mg.polygon(gpath, fill=255)

    m_bubble = Image.new('L', (W, H), 0)
    mb = ImageDraw.Draw(m_bubble)
    bx0, by0, bx1, by1 = 336, 172, 664, 500
    r = 78 * k
    mb.rounded_rectangle([X(bx0), Y(by0), X(bx1), Y(by1)], radius=r, fill=255)
    tail = [(806, 486), (912, 604), (1020, 486)] if False else [(436, 490), (512, 598), (588, 490)]
    mb.polygon([(X(a), Y(b)) for a, b in tail], fill=255)
    # top highlight arc? skip

    icon_mask = Image.fromarray(np.maximum(np.asarray(m_pocket), np.asarray(m_bubble)), 'L')

    # ---- glow ------------------------------------------------------------
    if glow:
        blur_r = max(6, int(round(46 * k)))
        g = icon_mask.filter(ImageFilter.GaussianBlur(blur_r))
        ga = (np.asarray(g, dtype=np.float32) * 0.72 * glow_scale).clip(0, 255).astype(np.uint8)
        glow_img = Image.new('RGBA', (W, H), (GLOW[0], GLOW[1], GLOW[2], 0))
        glow_img.putalpha(Image.fromarray(ga, 'L'))
        canvas.alpha_composite(glow_img)
        # tight inner glow
        g2 = icon_mask.filter(ImageFilter.GaussianBlur(max(2, int(round(14 * k)))))
        ga2 = (np.asarray(g2, dtype=np.float32) * 0.55).clip(0, 255).astype(np.uint8)
        glow2 = Image.new('RGBA', (W, H), (120, 220, 255, 0))
        glow2.putalpha(Image.fromarray(ga2, 'L'))
        canvas.alpha_composite(glow2)

    # ---- glass fill inside pocket ---------------------------------------
    gl = _grad_fill(m_glass, (X(0), Y(top_y), X(1000), Y(bot_y)), [(90, 210, 255), (70, 110, 255)], horizontal=False)
    ga_np = np.asarray(gl).copy()
    ga_np[..., 3] = (ga_np[..., 3].astype(np.float32) * 0.10).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(ga_np, 'RGBA'))

    # ---- bubble gradient (cyan -> cobalt) + pocket (cobalt -> violet) ----
    bub = _grad_fill(m_bubble, (X(0), Y(by0), X(1000), Y(by1)), [(104, 243, 255), (62, 132, 255), (98, 104, 255)])
    canvas.alpha_composite(bub)
    pock = _grad_fill(m_pocket, (X(0), Y(top_y), X(1000), Y(bot_y)), [(70, 160, 255), (103, 88, 255)])
    canvas.alpha_composite(pock)

    # ---- bubble content ---------------------------------------------------
    d = ImageDraw.Draw(canvas)
    DEEP_INK = (7, 15, 30)
    if variant == 'quote':
        # big heavy quote marks, negative-space style
        fq = ImageFont.truetype(F_CHAKRA, int(285 * k))
        d.text((X(510), Y(352)), '\u201c', font=fq, fill=DEEP_INK, anchor='mm')
    elif variant == 'bars':
        # three signal bars (dark)
        bw = 46 * k; gap = 32 * k; base_y = 438
        heights = [150, 226, 110]
        start = X(512) - (3 * bw + 2 * gap) / 2
        for i, hh in enumerate(heights):
            x = start + i * (bw + gap)
            d.rounded_rectangle([x, Y(base_y) - hh * k, x + bw, Y(base_y)], radius=bw * 0.22, fill=DEEP_INK)
    elif variant == 'quote2':
        # two geometric quote blocks (rounded square + angled tail)
        for cx in (X(448), X(576)):
            cy = Y(336)
            r1 = 34 * k
            d.ellipse([cx - r1, cy - r1, cx + r1, cy + r1], fill=DEEP_INK)
            d.polygon([(cx - r1 * 0.9, cy + 8 * k), (cx + r1 * 0.3, cy - 4 * k), (cx + r1 * 0.05, cy + 78 * k), (cx - r1 * 0.75, cy + 68 * k)], fill=DEEP_INK)

    # subtle top rim light on bubble & pocket
    rim = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(rim)
    dr.arc([X(bx0) + 8, Y(by0) + 8, X(bx1) - 8, Y(by1) - 8], 200, 300, fill=(210, 250, 255, 110), width=max(1, int(round(7 * k))))
    canvas.alpha_composite(rim)
    return (X(252), Y(by0), X(748), Y(bot_y))


def avatar(variant='quote', S=2):
    W = 1024
    img = _bg(W * S, W * S, glow_xy=(0.5, 0.44), glow_r=0.70, glow_strength=1.35)
    # HUD arcs / ticks behind mark
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = W * S / 2
    R = 408 * S
    for a0, a1 in ((198, 252), (-72, -18)):
        d.arc([c - R, c - R, c + R, c + R], a0, a1, fill=(88, 200, 255, 95), width=max(1, int(round(4 * S))))
    # tick dots
    import math
    for ang in (225, 315, 40, 140):
        r = R
        px = c + r * math.cos(math.radians(ang)); py = c + r * math.sin(math.radians(ang))
        rr = 7 * S
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(130, 235, 255, 160))
    img = Image.alpha_composite(img, lay)
    k = 0.78 * S
    draw_mark(img, (W * S - 1000 * k) / 2, (W * S - 1000 * k) / 2 + 8 * S, k, variant=variant)
    return img.resize((W, W), Image.LANCZOS)



def _text_mask(size, text, font, xy, anchor='ls'):
    m = Image.new('L', size, 0)
    ImageDraw.Draw(m).text(xy, text, font=font, fill=255, anchor=anchor)
    return m


def _put_grad_text(canvas, text, font, xy, colors, bbox, anchor='ls', horizontal=True):
    m = _text_mask(canvas.size, text, font, xy, anchor)
    g = _grad_fill(m, bbox, colors, horizontal=horizontal)
    canvas.alpha_composite(g)


def _draw_tracked(d, text, font, x0, x1, baseline, colors, fill_alpha=255):
    """Draw text stretched (via letter-spacing) across x0..x1; colors per-char list or single."""
    ws = [d.textlength(ch, font=font) for ch in text]
    if len(text) > 1:
        gap = (x1 - x0 - sum(ws)) / (len(text) - 1)
    else:
        gap = 0
    x = x0
    for i, (ch, w) in enumerate(zip(text, ws)):
        col = colors[i] if isinstance(colors, list) else colors
        d.text((x, baseline), ch, font=font, fill=col + ((fill_alpha,) if len(col) == 3 else ()), anchor='ls')
        x += w + gap


def logo_horizontal_tech(S=2, transparent=False):
    W, H = 2600, 900
    img = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0) if transparent \
                    else _bg(W * S, H * S, glow_xy=(0.18, 0.5), glow_r=0.78, glow_strength=0.9).getpixel((0, 0)))
    if not transparent:
        bg = _bg(W * S, H * S, glow_xy=(0.18, 0.48), glow_r=0.80, glow_strength=0.95)
        img = bg
        # horizontal scan glow accent line
        lay = Image.new('RGBA', img.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
        dl.line([(0, H * S - 44 * S), (W * S, H * S - 44 * S)], fill=(90, 170, 255, 26), width=max(1, int(2 * S)))
        img = Image.alpha_composite(img, lay)
    k = 0.74 * S
    ox = 116 * S
    oy = (H * S - (172 + 858) * k) / 2
    draw_mark(img, ox, oy, k, variant='bars')
    d = ImageDraw.Draw(img)
    # wordmark
    max_w = 1740 * S
    fs = int(272 * S)
    fb = ImageFont.truetype(F_CHAKRA, fs)
    gap0 = int(40 * S)
    w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    if w1 + gap0 + w2 > max_w:
        sc = max_w / (w1 + gap0 + w2)
        fs = int(fs * sc); fb = ImageFont.truetype(F_CHAKRA, fs); gap0 = int(gap0 * sc)
        w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    x = 770 * S
    base = 462 * S
    _put_grad_text(img, 'POCKET', fb, (x, base), [(236, 246, 255), (206, 228, 255)], (x, base - fs, x + w1, base + fs * 0.15), horizontal=False)
    tx = x + w1 + gap0
    _put_grad_text(img, 'TAKE', fb, (tx, base), [CYAN, BLUE, VIOLET], (tx, base - fs, tx + w2, base + fs * 0.15), horizontal=True)
    block_w = w1 + gap0 + w2
    # tagline with // prefix (tracked across the wordmark width)
    d = ImageDraw.Draw(img)
    tag = '// THE TAKE, IN YOUR POCKET.'
    tfs = int(74 * S)
    fm = ImageFont.truetype(F_MONO, tfs)
    nat = sum(d.textlength(c, font=fm) for c in tag)
    if nat > block_w * 0.96:
        tfs = int(tfs * block_w * 0.96 / nat); fm = ImageFont.truetype(F_MONO, tfs)
    cols = []
    for i, c in enumerate(tag):
        cols.append((96, 228, 255) if i < 2 else (150, 178, 210))
    _draw_tracked(d, tag, fm, x, x + block_w, 566 * S, cols)
    # thin gradient rule + end nodes
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
    y0, y1 = 606 * S, 610 * S
    segs = 64
    for i in range(segs):
        tt = i / (segs - 1)
        if tt < 0.55:
            u = tt / 0.55; a = np.array(CYAN); b = np.array(BLUE)
        else:
            u = (tt - 0.55) / 0.45; a = np.array(BLUE); b = np.array(VIOLET)
        col = tuple(int(v) for v in (a + (b - a) * u)) + (150,)
        xa = x + block_w * i / segs; xb = x + block_w * (i + 1) / segs + 1
        dl.rectangle([xa, y0, xb, y1], fill=col)
    rr = 6 * S
    dl.ellipse([x - rr, (y0 + y1) / 2 - rr, x + rr, (y0 + y1) / 2 + rr], fill=CYAN + (230,))
    dl.ellipse([x + block_w - rr, (y0 + y1) / 2 - rr, x + block_w + rr, (y0 + y1) / 2 + rr], fill=VIOLET + (230,))
    img = Image.alpha_composite(img, lay)
    return img.resize((W, H), Image.LANCZOS)


def logo_stacked_tech(S=2, transparent=True):
    W, H = 1400, 1500
    bg = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0)) if transparent else _bg(W * S, H * S, glow_xy=(0.5, 0.36), glow_r=0.6, glow_strength=1.0)
    img = bg
    k = 0.76 * S
    ox = (W * S - 1000 * k) / 2
    oy = 70 * S
    draw_mark(img, ox, oy, k, variant='bars')
    d = ImageDraw.Draw(img)
    fs = int(182 * S)
    fb = ImageFont.truetype(F_CHAKRA, fs)
    gap0 = int(28 * S)
    w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    if w1 + gap0 + w2 > 1180 * S:
        sc = 1180 * S / (w1 + gap0 + w2)
        fs = int(fs * sc); fb = ImageFont.truetype(F_CHAKRA, fs); gap0 = int(gap0 * sc)
        w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    block_w = w1 + gap0 + w2
    x = (W * S - block_w) / 2
    base = 1028 * S
    _put_grad_text(img, 'POCKET', fb, (x, base), [(236, 246, 255), (206, 228, 255)], (x, base - fs, x + w1, base + fs * 0.15), horizontal=False)
    tx = x + w1 + gap0
    _put_grad_text(img, 'TAKE', fb, (tx, base), [CYAN, BLUE, VIOLET], (tx, base - fs, tx + w2, base + fs * 0.15), horizontal=True)
    d = ImageDraw.Draw(img)
    tag = '// THE TAKE, IN YOUR POCKET.'
    tfs = int(50 * S)
    fm = ImageFont.truetype(F_MONO, tfs)
    nat = sum(d.textlength(c, font=fm) for c in tag)
    if nat > block_w * 0.98:
        tfs = int(tfs * block_w * 0.98 / nat); fm = ImageFont.truetype(F_MONO, tfs)
    cols = [((96, 228, 255) if i < 2 else (150, 178, 210)) for i in range(len(tag))]
    _draw_tracked(d, tag, fm, x, x + block_w, 1114 * S, cols)
    # short gradient underline centered
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
    y = 1152 * S; xa = (W * S - block_w * 0.42) / 2; xb = xa + block_w * 0.42
    for i in range(40):
        tt = i / 39
        col = tuple(int(v) for v in (np.array(CYAN) * (1 - tt) + np.array(VIOLET) * tt)) + (170,)
        dl.rectangle([xa + (xb - xa) * i / 40, y, xa + (xb - xa) * (i + 1) / 40 + 1, y + 4 * S], fill=col)
    img = Image.alpha_composite(img, lay)
    return img.resize((W, H), Image.LANCZOS)


if __name__ == '__main__':
    # ---- deliverables ----
    a = avatar('bars')
    a.convert('RGB').save(OUT / 'pocket-take_avatar_tech_1024.png')
    h = logo_horizontal_tech(2, False); h.convert('RGB').save(OUT / 'pocket-take_logo_tech_horizontal_2600x900.png')
    ht = logo_horizontal_tech(2, True); ht.save(OUT / 'pocket-take_logo_tech_horizontal_transparent_2600x900.png')
    st = logo_stacked_tech(2, True); st.save(OUT / 'pocket-take_logo_tech_stacked_transparent_1400x1500.png')
    # previews
    h.convert('RGB').resize((1300, 450), Image.LANCZOS).save('/tmp/hm/tech_logo_view.jpg', quality=93)
    st_preview = Image.new('RGB', st.size, DEEP); st_preview.paste(st, (0, 0), st)
    st_preview.resize((560, 600), Image.LANCZOS).save('/tmp/hm/tech_logo_stacked_view.jpg', quality=93)
    print('tech brand kit done')
