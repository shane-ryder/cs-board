from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
ROOT = Path('/home/hnz/project/cs-board/assets')
OUT = ROOT / 'brand'
INK = (30, 41, 55)
BG = (251, 248, 242)
ACCENT = (226, 110, 30)
MUTED = (98, 110, 124)
CREAM = (251, 248, 242)
FB = str(ROOT / 'fonts' / 'ArchivoBlack-Regular.ttf')
FM = str(ROOT / 'fonts' / 'PermanentMarker-Regular.ttf')

def _q(p0, p1, p2, n=16):
    return [((1-t)**2*p0[0] + 2*(1-t)*t*p1[0] + t*t*p2[0],
             (1-t)**2*p0[1] + 2*(1-t)*t*p1[1] + t*t*p2[1]) for t in [i / n for i in range(n + 1)]]

def draw_icon(img, ox, oy, k, pocket_fill=BG):
    """Pocket Take icon in a 1000x1000 local box (ticket-pocket + speech bubble)."""
    d = ImageDraw.Draw(img)
    X = lambda v: ox + v * k
    Y = lambda v: oy + v * k
    W = max(1, int(round(30 * k)))
    # tapered shirt pocket (clean closed path)
    pts = [(232, 450), (262, 800)] + _q((262, 800), (270, 884), (358, 884))[1:] \
          + _q((642, 884), (730, 884), (738, 800))[1:] + [(768, 450)]
    P = [(X(a), Y(b)) for a, b in pts]
    d.polygon(P, fill=pocket_fill)
    d.line(P + [P[0]], fill=INK, width=W, joint='curve')
    # hem line
    d.line([(X(256), Y(552)), (X(744), Y(552))], fill=INK, width=max(1, int(15 * k)))
    # speech bubble (front) + tail
    bx0, by0, bx1, by1 = 300, 176, 700, 506
    rr = 84 * k
    d.rounded_rectangle([X(bx0), Y(176), X(bx1), Y(by1)], radius=rr, fill=ACCENT, outline=INK, width=W)
    tail = [(446, 498), (512, 612), (580, 498)]
    d.polygon([(X(a), Y(b)) for a, b in tail], fill=ACCENT)
    d.line([(X(446), Y(498)), (X(512), Y(612)), (X(580), Y(498))], fill=INK, width=W, joint='curve')
    # clean inner edge + open seam for tail
    d.rounded_rectangle([X(bx0 + 18), Y(by0 + 18), X(bx1 - 18), Y(by1 - 12)], radius=68 * k, fill=ACCENT)
    d.rectangle([X(450), Y(488), X(576), Y(520)], fill=ACCENT)
    # two cream text bars
    d.rounded_rectangle([X(374), Y(292), X(632), Y(344)], radius=26 * k, fill=CREAM)
    d.rounded_rectangle([X(374), Y(388), X(560), Y(440)], radius=26 * k, fill=CREAM)

def avatar(S=3):
    W = 1024
    img = Image.new('RGB', (W * S, W * S), BG)
    draw_icon(img, 22 * S, 22 * S, 0.98 * S)
    return img.resize((W, W), Image.LANCZOS)

def logo_horizontal(S=2, transparent=False):
    W, H = 2600, 900
    img = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0) if transparent else BG + (255,))
    k = 0.76 * S
    ox, oy = 80 * S, 90 * S
    draw_icon(img, ox, oy, k, pocket_fill=BG)
    icon_right = ox + 768 * k
    d = ImageDraw.Draw(img)
    fs = 236 * S
    fb = ImageFont.truetype(FB, fs)
    gap = 34 * S
    w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    max_w = W * S - (icon_right + 70 * S) - 70 * S
    if w1 + gap + w2 > max_w:
        sc = max_w / (w1 + gap + w2)
        fs = int(fs * sc); fb = ImageFont.truetype(FB, fs); gap = int(gap * sc)
        w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    x = icon_right + 96 * S
    baseline = 475 * S
    d.text((x, baseline), 'POCKET', font=fb, fill=INK, anchor='ls')
    d.text((x + w1 + gap, baseline), 'TAKE', font=fb, fill=ACCENT, anchor='ls')
    tag = 'THE TAKE, IN YOUR POCKET.'
    word_span = w1 + gap + w2
    fs_t = int(72 * S)
    fm = ImageFont.truetype(FM, fs_t)
    nat = d.textlength(tag, font=fm)
    if nat > word_span * 0.985:
        fs_t = int(fs_t * word_span * 0.985 / nat)
        fm = ImageFont.truetype(FM, fs_t)
    widths = [d.textlength(ch, font=fm) for ch in tag]
    spacing = (word_span - sum(widths)) / max(1, len(tag) - 1)
    tx = x
    for ch, cw in zip(tag, widths):
        d.text((tx, 588 * S), ch, font=fm, fill=(76, 89, 104), anchor='ls')
        tx += cw + spacing
    # orange hand-drawn underline swash spanning the full wordmark
    sw = max(1, int(round(9 * S)))
    pts = []
    for i in range(34):
        t = i / 33
        pts.append((x + t * word_span, 622 * S + (4 if i % 5 in (1, 2) else (-3 if i % 5 == 3 else 0)) * S))
    d.line(pts, fill=ACCENT, width=sw, joint='curve')
    return img.resize((W, H), Image.LANCZOS)

def logo_stacked(S=2, transparent=True):
    W, H = 1400, 1500
    img = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0) if transparent else BG + (255,))
    k = 0.82 * S
    ox, oy = (W * S - 1000 * k) / 2, 60 * S
    draw_icon(img, ox, oy, k, pocket_fill=BG)
    d = ImageDraw.Draw(img)
    fb = ImageFont.truetype(FB, 176 * S)
    w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb); gap = 26 * S
    if w1 + gap + w2 > 1180 * S:
        sc = 1180 * S / (w1 + gap + w2)
        fb = ImageFont.truetype(FB, int(176 * S * sc)); gap = int(gap * sc)
        w1 = d.textlength('POCKET', font=fb); w2 = d.textlength('TAKE', font=fb)
    x = (W * S - (w1 + gap + w2)) / 2; y = 1025 * S
    d.text((x, y), 'POCKET', font=fb, fill=INK, anchor='ls')
    d.text((x + w1 + gap, y), 'TAKE', font=fb, fill=ACCENT, anchor='ls')
    fm = ImageFont.truetype(FM, 62 * S)
    tag = 'THE TAKE, IN YOUR POCKET.'
    tw = d.textlength(tag, font=fm)
    d.text(((W * S - tw) / 2, 1120 * S), tag, font=fm, fill=MUTED, anchor='ls')
    return img.resize((W, H), Image.LANCZOS)

if __name__ == '__main__':
    a = avatar(); a.save(OUT / 'pocket-take_avatar_1024.png')
    h = logo_horizontal(2, False).convert('RGB'); h.save(OUT / 'pocket-take_logo_horizontal_2600x900.png')
    ht = logo_horizontal(2, True); ht.save(OUT / 'pocket-take_logo_horizontal_transparent_2600x900.png')
    st = logo_stacked(2, True); st.save(OUT / 'pocket-take_logo_stacked_transparent_1400x1500.png')
    print('done')
