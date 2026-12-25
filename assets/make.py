"""Draws every graphic of the profile page: python assets/make.py [name ...]
Needs python-numpy, python-cairo and ffmpeg; the Root card reads its sprites from ../root."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

import cairo
import numpy as np

OUT = Path(__file__).resolve().parent
FPS, T = 15, 6                                  # every loop lasts 6 seconds and closes on itself
TAU = 2 * np.pi
THEMES = {"dark": ((242, 239, 232), (169, 156, 255)), "light": ((36, 36, 44), (104, 84, 214))}   # ink, accent
FONT = "JetBrainsMono Nerd Font"
rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731


class Img:
    """Opacity plus a colour index; dots never add up, the brightest wins."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.a = np.zeros(w * h, np.float32)
        self.c = np.zeros(w * h, np.uint8)
        self.rgb = {}                           # colour index >= 2: fixed colours

    def dots(self, x, y, r, k, tint=0):
        x, y, r, k = (np.broadcast_to(np.asarray(v, np.float32), np.shape(x)).ravel() for v in (x, y, r, k))
        ok = (k > .01) & (x > -9) & (y > -9) & (x < self.w + 9) & (y < self.h + 9)
        x, y, r, k = x[ok], y[ok], r[ok], np.minimum(k[ok], 1)
        if not len(x):
            return
        n = int(np.ceil(r.max() + .5))
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                px, py = ix + dx, iy + dy
                v = k * np.clip(r + .5 - np.hypot(px + .5 - x, py + .5 - y), 0, 1)
                m = (v > .01) & (px >= 0) & (py >= 0) & (px < self.w) & (py < self.h)
                q, v = py[m] * self.w + px[m], v[m]
                win = v > self.a[q]
                np.maximum.at(self.a, q, v)
                self.c[q[win]] = tint

    def cover(self, mask, k=1.0, tint=0):       # mask: h x w, 0..1
        m = mask.ravel() * k
        win = m > self.a
        self.a[win], self.c[win] = m[win], tint

    def rgba(self, theme, back=None):
        cols = np.zeros((256, 3), np.float32)
        cols[0], cols[1] = THEMES[theme]
        for i, c in self.rgb.items():
            cols[i] = c
        o = np.empty((self.w * self.h, 4), np.float32)
        o[:, :3], o[:, 3] = cols[self.c], self.a * 255
        if back:
            o[:, :3] = o[:, :3] * self.a[:, None] + np.array(back) * (1 - self.a[:, None])
            o[:, 3] = 255
        return o.astype(np.uint8).reshape(self.h, self.w, 4)


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- pieces
def disc(n, rout=33, seed=11):
    """Dots of the accretion disc: m equal copies, so after T each takes the next one's place."""
    g, r, a, w, s, k = np.random.default_rng(seed), [], [], [], [], []
    while len(r) < n:
        q = 6 + (rout - 6) * g.random() ** 1.2
        m = max(1, round(TAU / (11 / q * T)))
        a0, sz, kk = TAU * g.random(), .75 + .35 * g.random(), .5 + .5 * g.random()
        for i in range(m):
            r.append(q); a.append(a0 + TAU * i / m); w.append(TAU / m / T); s.append(sz); k.append(kk)
    return [np.array(v) for v in (r, a, w, s, k)]


def hole(img, d, t, cx, cy, ppm, size=1.0, gain=1.0, inc=80, rout=33, shrink=1.0):
    """The same light bending as blackhole-wall: Schwarzschild metric, Beloborodov's approximation, Doppler."""
    r, a0, w, s, k = d
    i, f = np.radians(inc), a0 - w * t
    ca = 1 - (1 - np.sin(i) * np.cos(f)) * (1 - 2 / r)
    b = r * np.sqrt(np.maximum(0, 1 - ca * ca)) / np.sqrt(1 - 2 / r)
    x, y = -np.sin(f), -np.cos(f) * np.cos(i)
    n = np.hypot(x, y) + 1e-9
    x, y = b * x / n, b * y / n
    z = (1 + r ** -1.5 * x * np.sin(i)) / np.sqrt(1 - 3 / r)
    fl = (r / 9) ** -1.9 * (1 - np.sqrt(5.6 / r)) * 3.2 * (1 - np.clip((r - 9) / (rout - 9), 0, 1)) ** 1.4 / z ** 4 * k * 2.1
    img.dots(cx + x * ppm * shrink, cy - y * ppm * shrink, size * s, fl * gain)
    q = np.arange(150) * TAU / 150 + TAU / 10 * t / T
    x, y = 5.25 * np.cos(q), 5.25 * np.sin(q)
    m = y > -1
    img.dots(cx + x[m] * ppm * shrink, cy - y[m] * ppm * shrink, size * .75, np.where(x[m] < 0, .95, .6))


def stars(img, t, n, seed=5, keep=None):
    g = np.random.default_rng(seed)
    x, y, f, p = g.random(n) * img.w, g.random(n) * img.h, g.random(n), g.random(n) * TAU
    m = np.ones(n, bool) if keep is None else keep(x, y)
    k = (.14 + .5 * f * f) * (.65 + .35 * np.sin(g.integers(1, 4, n) * TAU * t / T + p))
    img.dots(x[m], y[m], (.6 + .6 * f)[m], k[m]); m &= np.arange(n) % 9 == 0
    img.dots(x[m], y[m], (.7 + .6 * f)[m], k[m] * 1.5, 1)


def text_mask(w, h, items):                     # items: (text, x, baseline, size, bold, anchor 0..1, spacing)
    s = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    c = cairo.Context(s)
    for txt, x, y, size, bold, anchor, sp in items:
        c.select_font_face(FONT, 0, int(bold)); c.set_font_size(size)
        adv = [c.text_extents(ch).x_advance + sp for ch in txt]
        x -= (sum(adv) - sp) * anchor
        for ch, d in zip(txt, adv):
            c.move_to(x, y); c.show_text(ch); x += d
    s.flush()
    return np.frombuffer(s.get_data(), np.uint8).reshape(h, s.get_stride())[:, :w] / 255


def text_dots(w, h, items, step):
    m = text_mask(w, h, items)
    ys = np.arange(step / 2, h, step * .866)
    p = np.array([(x + (j % 2) * step / 2, y) for j, y in enumerate(ys) for x in np.arange(step / 2, w - step, step)])
    return p[m[p[:, 1].astype(int), p[:, 0].astype(int)] > .5]


def wave(img, t, y, amp, x0=0, x1=None):        # a merger's gravitational wave: grows, speeds up, rings down
    x1 = x1 or img.w
    u = np.linspace(0, 1, int((x1 - x0) / 2.6))
    g = np.where(u < .84, .12 + .88 * (u / .84) ** 3, np.exp(-(u - .84) * 28))
    for k in (1, 0):
        ph = 120 * (1 - np.maximum(0, 1 - u * .93) ** .62) - .55 * k - 3 * TAU * t / T
        img.dots(x0 + u * (x1 - x0), y - np.sin(ph) * g * amp, .8 if k else 1.1, (.5 if k else .95) * (.35 + .65 * g) * smooth(0, .06, u) * smooth(1, .95, u), k)


# ---------------------------------------------------------------- animated graphics
CACHE = {}


def once(key, make):
    if key not in CACHE:
        CACHE[key] = make()
    return CACHE[key]


def banner(t, theme):
    w, h = 1280, 440
    img, cx, cy, ppm = Img(w, h), 640, 196, 8.6
    d = once("disc", lambda: disc(17000))
    P = once("name", lambda: text_dots(w, h, [("Andrea Domeniconi", cx, 360, 78, True, .5, 1)], 3.3))
    g = np.random.default_rng(3); r1, r2 = g.random(len(P)), g.random(len(P))
    out, back = 3.5, 4.75                       # the name falls in, then bursts out again
    pulse = np.exp(-((t - back) / .22) ** 2)
    stars(img, t, 260, keep=lambda x, y: ~((np.abs(x - cx) < 300) & (y < 260)))
    hole(img, d, t, cx, cy, ppm, 1.05, 1 + .9 * pulse, shrink=1 - .07 * smooth(4, back, t) * smooth(5.3, back, t))
    dx, dy = P[:, 0] - cx, P[:, 1] - cy
    if t < back:
        e = np.clip((t - out - .45 * r1) / .75, 0, 1) ** 2.2
        a, s, k = 2.6 * e, 1 - e, 1 - .5 * e
    else:
        e = np.clip((t - back - .12 * r1) / (.75 + .3 * r2), 0, 1); e = 1 - (1 - e) ** 3
        a, s, k = -1.5 * (1 - e) * (r2 - .3), e, .4 + .6 * e
    sweep = np.exp(-(((P[:, 0] - 180) / 920 - (t - .6) / 2.2) / .05) ** 2)      # a lilac glint crosses the name
    x, y = cx + (dx * np.cos(a) - dy * np.sin(a)) * s, cy + (dx * np.sin(a) + dy * np.cos(a)) * s
    k = np.where(s < .03, 0, k)
    img.dots(x, y, 1.5, k); m = sweep > .35
    if t < out:
        img.dots(x[m], y[m], 1.75, np.minimum(1, sweep[m] + .5) + .01, 1)
    sub = once("sub", lambda: text_mask(w, h, [("SOC Analyst  ·  Blue Team  ·  Arch Linux", cx, 412, 21, False, .5, 1.5)]))
    img.cover(sub, .72)
    return img


def divider(t, theme):
    img = Img(1280, 84)
    wave(img, t, 42, 32)
    return img


def card_blackhole(t, theme):
    img = Img(600, 250)
    stars(img, t, 90)
    hole(img, once("disc", lambda: disc(17000)), t, 300, 150, 7.6)
    return img


def card_handctl(t, theme):
    img, g = Img(600, 250), np.random.default_rng(2)
    stars(img, t, 70, 8)
    poses = [(1, 1, 1, 1, 1), (0, 1, 1, 0, 0), (0, 1, 0, 0, 1), (1, 0, 0, 0, 0), (0, 1, 1, 1, 0), (0, 1, 0, 0, 0)]
    i = int(t) % 6; e = smooth(0, .35, t - int(t)); a, b = poses[i - 1], poses[i]
    cx, cy = 300, 166
    F = [(-36, 22, -58, 64, 11), (-29, -36, -11, 92, 10), (-9, -43, -3, 102, 10.5), (12, -40, 5, 94, 10), (32, -30, 14, 74, 9)]   # x, y, angle, length, half width
    n = 2600                                    # palm
    q, r = g.random(n) * TAU, np.sqrt(g.random(n))
    x, y = np.sign(np.cos(q)) * np.abs(np.cos(q)) ** .7 * r * 45, np.sign(np.sin(q)) * np.abs(np.sin(q)) ** .7 * r * 50
    img.dots(cx + x, cy + 14 + y, 1, (.26 + .7 * r ** 5))
    n = 500; q = g.random(n)                    # wrist
    side = g.random(n) * 2 - 1
    img.dots(cx + side * (30 - 3 * q), cy + 58 + q * 40, 1, (.14 + .7 * np.abs(side) ** 6) * (1 - q))
    bones = []
    for f, (bx, by, ang, ln, hw) in enumerate(F):
        up = a[f] + (b[f] - a[f]) * e; s = .30 + .70 * up; an = np.radians(ang * (1 if f else .55 + .45 * up)); dx, dy = np.sin(an), -np.cos(an)
        n = int(ln * 17); u, v = g.random(n), g.random(n) * 2 - 1
        L = ln * s; tip = np.clip((u * L - (L - hw)) / hw, 0, 1); wd = hw * (1 - .14 * u) * np.sqrt(1 - tip ** 2 * .98)
        x, y = cx + bx + dx * u * L - dy * v * wd, cy + by + dy * u * L + dx * v * wd
        img.dots(x, y, 1, (.28 + .72 * np.maximum(np.abs(v) ** 6, tip ** 3)) * (.7 + .3 * up))
        bones.append([(0, 62), (bx, by)] + [(bx + dx * L * c, by + dy * L * c) for c in (.4, .7, .95)])
    for bn in bones:                            # the 21 points MediaPipe tracks
        for (x0, y0), (x1, y1) in zip(bn, bn[1:]):
            u = np.arange(0, 1, 5 / max(5, np.hypot(x1 - x0, y1 - y0)))
            img.dots(cx + x0 + (x1 - x0) * u, cy + y0 + (y1 - y0) * u, 1, .97, 1)
        p = np.array(bn); img.dots(cx + p[:, 0], cy + p[:, 1], 3.1, 1, 1)
    for sx in (-1, 1):                          # framing corners
        for sy in (-1, 1):
            u = np.arange(0, 22, 4.)
            img.dots(cx + sx * (108 - u), cy - 42 + sy * 116 + 0 * u, .9, .6); img.dots(cx + sx * 108 + 0 * u, cy - 42 + sy * (116 - u), .9, .6)
    return img


def card_nefi(t, theme):
    img, g, cx, cy = Img(600, 250), np.random.default_rng(4), 300, 122
    stars(img, t, 70, 9)

    def inside(x, y):                           # shield: peaked top, straight sides, pointed bottom
        return (np.abs(x) < np.where(y < 0, 1, 1 - np.maximum(y, 0) ** 2.1)) & (y > -1 + .2 * np.abs(x) ** 1.4)
    n = 13000; x, y = g.random(n) * 2 - 1, g.random(n) * 2 - 1
    m = inside(x, y); x, y = x[m], y[m]
    X, Y = x * 82, y * 100
    ang, sw = np.arctan2(Y, X), TAU * t / T * 2
    lag = (sw - ang) % TAU
    k = .12 + .75 * np.exp(-lag * 1.3)
    rim = ~inside(x * 1.065, y * 1.05)
    img.dots(cx + X, cy + Y, 1, np.where(rim, .9, k * (.5 + .5 * g.random(len(x)))))
    for r in (26, 52):
        q = np.arange(0, TAU, 5 / r); img.dots(cx + r * np.cos(q), cy + r * np.sin(q), .8, .45)
    u = np.arange(0, 76, 2.6)
    img.dots(cx + u * np.cos(sw), cy + u * np.sin(sw), 1, .95)
    for bx, by in ((34, -38), (-44, -20), (-18, 44), (22, 30)):     # what the sweep finds
        lag = (sw - np.arctan2(by, bx)) % TAU; q = np.arange(12) * TAU / 12
        img.dots(np.array([cx + bx]), np.array([cy + by]), 3.4, np.exp(-lag * .45), 1)
        rr = 5 + 9 * lag / TAU * 2; img.dots(cx + bx + rr * np.cos(q), cy + by + rr * np.sin(q), .9, np.exp(-lag * 1.1), 1)
    return img


def looks():
    res = []
    for look in ("sprout", "onion", "tropea"):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["XDG_CONFIG_HOME"] = tmp
            c = Path(tmp) / "claude-mascot"; c.mkdir(); (c / "config.json").write_text(json.dumps({"look": look}))
            ld = SourceFileLoader(look, str(OUT.parent.parent / "root/claude-mascot"))
            sys.dont_write_bytecode = True
            m = module_from_spec(spec_from_loader(look, ld)); ld.exec_module(m)
            res.append(m.frames())
    return res


def card_root(t, theme):
    img, fr, z = Img(600, 250), once("looks", looks), 7
    stars(img, t, 60, 7, keep=lambda x, y: y < 70)
    pal, a, c = {}, img.a.reshape(img.h, img.w), img.c.reshape(img.h, img.w)
    n = int(t * 4 + .001)                       # Root runs at 4 frames per second; 24 frames per loop
    for i, f in enumerate(fr):
        seq = [f["thinking"][k % 8] for k in range(8)] + f["done"][:16] if i == 1 else [f["idle"][(k + 6 * i) % 24] for k in range(24)]
        px, x0, y0 = seq[n], 26 + i * 200, 96
        if theme == "light":                    # an outline, or the white onion vanishes on a white page
            for x, y in {(x + dx, y + dy) for x, y in px for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0))} - set(px):
                sl = np.s_[y0 + y * z:y0 + (y + 1) * z, x0 + x * z:x0 + (x + 1) * z]; a[sl], c[sl] = 1, 2
        for (x, y), col in px.items():
            q = pal.setdefault(col, len(pal) + 3)
            sl = np.s_[y0 + y * z:y0 + (y + 1) * z, x0 + x * z:x0 + (x + 1) * z]; a[sl], c[sl] = 1, q
    img.rgb = {v: rgb(k) for k, v in pal.items()} | {2: (70, 70, 80)}
    return img


ANIM = {f.__name__.replace("card_", "card-"): f for f in (banner, divider, card_blackhole, card_handctl, card_nefi, card_root)}


def render(job):
    name, theme = job
    fps = 4 if name == "card-root" else FPS
    first = ANIM[name](0, theme)
    out = OUT / f"{name}-{theme}.webp"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{first.w}x{first.h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libwebp_anim", *(["-lossless", "1"] if name == "card-root" else ["-quality", "34"]), "-compression_level", "3", "-loop", "0", str(out)], stdin=subprocess.PIPE)
    for i in range(T * fps):
        p.stdin.write(ANIM[name](i / fps, theme).rgba(theme).tobytes())
    p.stdin.close()
    return f"{out.name}  {out.stat().st_size // 1024} KB" if p.wait() == 0 else f"{name} FAILED"


# ---------------------------------------------------------------- titles (svg): 5x7 dot matrix with a passing glint
GLYPH = dict(A="7E1111117E", B="7F49494936", C="3E41414122", D="7F4141221C", E="7F49494941", F="7F09090901", G="3E4149497A", H="7F0808087F", I="00417F4100",
             J="2040413F01", K="7F08142241", L="7F40404040", M="7F020C027F", N="7F0408107F", O="3E4141413E", P="7F09090906", Q="3E4151215E", R="7F09192946",
             S="4649494931", T="01017F0101", U="3F4040403F", V="1F2040201F", W="3F4038403F", X="6314081463", Y="0708700807", Z="6151494543")


def title(name, text, theme):
    ink, acc = ("#%02x%02x%02x" % c for c in THEMES[theme])
    z, x, body = 4, 3, []
    for ch in text:
        if ch == " ":
            x += 3 * z; continue
        for c in range(5):
            bits = int(GLYPH[ch][2 * c:2 * c + 2], 16)
            on = [r for r in range(7) if bits >> r & 1]
            off = [r for r in range(7) if r not in on]
            body.append(f'<g style="animation-delay:{(x + c * z) / 130:.2f}s">' + "".join(f'<circle cx="{x + c * z}" cy="{4 + r * z}" r="1.65"/>' for r in on) + "</g>")
            body.append("".join(f'<circle class="o" cx="{x + c * z}" cy="{4 + r * z}" r=".6"/>' for r in off))
        x += 6 * z
    (OUT / f"title-{name}-{theme}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{x}" height="32" viewBox="0 0 {x} 32" role="img" aria-label="{text.title()}"><style>'
        f'g{{fill:{ink};animation:s 7s infinite}}.o{{fill:{ink};opacity:.18}}@keyframes s{{0%,9%,100%{{fill:{ink}}}4%{{fill:{acc}}}}}'
        f'@media(prefers-reduced-motion:reduce){{g{{animation:none}}}}</style>{"".join(body)}</svg>\n')


# ---------------------------------------------------------------- still pictures to upload by hand
def still(name):
    if name == "avatar":
        img = Img(800, 800); stars(img, 0, 260, 6)
        hole(img, disc(42000), 0, 400, 455, 13.5, 1.5)
    else:
        art, head, sub = {"blackhole-wall": (card_blackhole, "blackhole-wall", "A wallpaper that builds your terminal"),
                          "root": (card_root, "Root", "A mascot for Claude Code in your status bar"),
                          "handctl": (card_handctl, "handctl", "Control Linux with hand gestures")}[name]
        img = Img(1280, 640); stars(img, 0, 300, 6, keep=lambda x, y: (y < 90) | (np.abs(x - 640) > 600))
        if name == "blackhole-wall":
            hole(img, disc(30000), 0, 640, 290, 14, 1.35)
        else:                                   # the card, twice as big
            c = art(1.75 if name == "root" else 1.9, "dark"); big = lambda v: v.reshape(250, 600).repeat(2, 0).repeat(2, 1)  # noqa: E731
            img.a.reshape(640, 1280)[:500, 40:1240] = big(c.a)
            img.c.reshape(640, 1280)[:500, 40:1240] = big(c.c)
            img.rgb = c.rgb
        P = text_dots(1280, 640, [(head, 640, 568, 80, True, .5, 1)], 3.4); img.dots(P[:, 0], P[:, 1], 1.6, 1)
        img.cover(text_mask(1280, 640, [(sub, 640, 614, 25, False, .5, 1)]), .75)
    f = OUT / "upload" / f"{name}.png"; f.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{img.w}x{img.h}", "-i", "-", "-pix_fmt", "rgb24", str(f)],
                   input=img.rgba("dark", (6, 6, 8)).tobytes(), check=True)
    return f"upload/{f.name}  {f.stat().st_size // 1024} KB"


if __name__ == "__main__":
    want = sys.argv[1:]
    for n, txt in (("security", "SECURITY"), ("setup", "DREAM SETUP"), ("now", "WORKING ON"), ("background", "BACKGROUND"), ("contact", "CONTACT")):
        for th in THEMES:
            title(n, txt, th)
    with ProcessPoolExecutor(min(12, os.cpu_count() or 4)) as ex:
        a = ex.map(render, [(n, th) for n in ANIM for th in THEMES if not want or n in want])
        b = ex.map(still, [n for n in ("avatar", "blackhole-wall", "root", "handctl") if not want or n in want])
        print(*a, *b, sep="\n")
