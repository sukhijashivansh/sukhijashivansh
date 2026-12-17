#!/usr/bin/env python3
"""Time-aware pixel-art landscape for a GitHub profile README.

Renders a looping GIF whose sky, light, sun, moon and clock match the real
time (and real sun/moon position) at a location. Run it on a schedule (see
.github/workflows/landscape.yml) and the README image follows the day.

  python generate.py --out landscape.gif
  python generate.py --time 2026-12-17T18:05 --out sunset.gif   # preview any time
"""
import argparse
import math
import os
import random
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 400, 200          # art resolution
SCALE = 2                # output pixel size -> 800x400
F = 60                   # frames per loop
DELAY = 80               # ms per frame
HOR = 130                # lake surface line
SUN_LINE = 100           # screen y of a body at altitude 0 (behind the far range)
TAU = 2 * math.pi

YY, XX = np.mgrid[0:H, 0:W].astype(float)
_B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0
BAYER = np.tile(_B4, (H // 4 + 1, W // 4 + 1))[:H, :W]


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(c1[i] + (c2[i] - c1[i]) * t for i in range(3))


def vmix(a, b, t):
    """Vectorised colour mix: a,b broadcastable (...,3); t (...)."""
    t = np.asarray(t, dtype=float)
    return a + (np.asarray(b, dtype=float) - a) * (t[..., None] if t.ndim else t)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def hsh(*a):
    x = 0x345678
    for v in a:
        x = (x ^ (int(v) * 0x9E3779B1)) & 0xFFFFFFFF
        x = ((x << 13) | (x >> 19)) & 0xFFFFFFFF
        x = (x * 0x85EBCA6B + 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return (x & 0xFFFF) / 65536.0


def loop_off(t, r, k=1, ph=0.0):
    """Offset that travels a circle once every F/k frames -> seamless loops."""
    a = TAU * k * t / F + ph
    return r * math.cos(a), r * math.sin(a)


class Noise:
    """Smooth value noise on a wrapping lattice (vectorised)."""

    def __init__(self, seed, n=256):
        self.g = np.random.default_rng(seed).random((n, n))
        self.n = n

    def __call__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        xi = np.floor(x).astype(np.int64)
        yi = np.floor(y).astype(np.int64)
        xf, yf = x - xi, y - yi
        u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
        n = self.n
        x0, x1, y0, y1 = xi % n, (xi + 1) % n, yi % n, (yi + 1) % n
        a, b, c, d = self.g[y0, x0], self.g[y0, x1], self.g[y1, x0], self.g[y1, x1]
        return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v

    def fbm(self, x, y, octaves=4, offs=None):
        s = norm = 0.0
        amp, f = 0.5, 1.0
        for o in range(octaves):
            ox, oy = offs[o] if offs else (0.0, 0.0)
            s = s + amp * self(x * f + o * 19.1 + ox, y * f + o * 7.7 + oy)
            norm += amp
            amp *= 0.5
            f *= 2.03
        return s / norm


def interp_table(table, alt):
    if alt <= table[0][0]:
        return list(table[0][1:])
    for r0, r1 in zip(table, table[1:]):
        if alt <= r1[0]:
            t = (alt - r0[0]) / (r1[0] - r0[0])
            return [mix(c0, c1, t) if isinstance(c0, tuple) else lerp(c0, c1, t)
                    for c0, c1 in zip(r0[1:], r1[1:])]
    return list(table[-1][1:])


def blend(img, ys, xs, col, a):
    """Alpha-blend colour(s) into img at pixel positions (rounded, clipped)."""
    ys = np.round(np.asarray(ys, dtype=float)).astype(np.int64).ravel()
    xs = np.round(np.asarray(xs, dtype=float)).astype(np.int64).ravel()
    m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    if not m.any():
        return
    col = np.broadcast_to(np.asarray(col, dtype=float), (len(xs), 3))[m]
    a = np.broadcast_to(np.asarray(a, dtype=float), (len(xs),))[m]
    ys, xs = ys[m], xs[m]
    img[ys, xs] = img[ys, xs] + (col - img[ys, xs]) * a[:, None]


# ---------------------------------------------------------------- astronomy
def solar(dt_utc, lon):
    n = dt_utc.timetuple().tm_yday
    hr = dt_utc.hour + dt_utc.minute / 60 + dt_utc.second / 3600
    g = 2 * math.pi / 365 * (n - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hr * 60 + eqt + 4 * lon
    ha = (tst / 4 - 180 + 180) % 360 - 180
    return decl, ha


def altitude(lat, decl, ha):
    la = math.radians(lat)
    s = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(math.radians(ha))
    return math.degrees(math.asin(clamp(s, -1, 1)))


def rise_ha(lat, decl, h0=-0.833):
    la = math.radians(lat)
    c = (math.sin(math.radians(h0)) - math.sin(la) * math.sin(decl)) / (math.cos(la) * math.cos(decl))
    return math.degrees(math.acos(clamp(c, -1, 1)))


SYNODIC = 29.530588853


def body_screen(ha, ha0, alt, max_alt):
    x = W * (0.06 + 0.88 * (ha + ha0) / (2 * ha0))
    y = SUN_LINE - (alt / max(max_alt, 10)) * (SUN_LINE - 24)
    return x, y


def sun_phase(a, ha):
    if a < -12:
        return "NIGHT"
    if a < -0.8:
        return "DUSK" if ha > 0 else "DAWN"
    if a < 8:
        return "SUNSET" if ha > 0 else "SUNRISE"
    if ha < -18:
        return "MORNING"
    if ha <= 18:
        return "NOON"
    return "AFTERNOON"


def phase_at(local_dt, lat, lon):
    decl, ha = solar(local_dt.astimezone(timezone.utc), lon)
    return sun_phase(altitude(lat, decl, ha), ha)


# ---------------------------------------------------------------- colour tables
SKY_AM = [  # alt, top, mid, horizon  (night: a bright anime-style blue/violet)
    (-90, (10, 16, 52), (28, 40, 108), (96, 80, 164)),
    (-18, (10, 16, 52), (28, 40, 108), (100, 82, 166)),
    (-10, (14, 22, 66), (44, 50, 124), (128, 90, 166)),
    (-4, (26, 36, 92), (84, 76, 136), (226, 132, 124)),
    (0, (56, 86, 156), (164, 126, 158), (255, 170, 112)),
    (5, (76, 126, 198), (164, 176, 208), (255, 206, 152)),
    (12, (66, 142, 222), (126, 188, 238), (200, 228, 250)),
    (30, (46, 126, 228), (106, 176, 243), (180, 220, 252)),
    (90, (38, 116, 228), (96, 170, 243), (174, 218, 252)),
]
SKY_PM = [
    (-90, (10, 16, 52), (28, 40, 108), (96, 80, 164)),
    (-18, (10, 16, 52), (28, 40, 108), (100, 82, 166)),
    (-10, (18, 20, 70), (60, 44, 126), (146, 76, 146)),
    (-4, (32, 32, 88), (110, 64, 128), (242, 108, 88)),
    (0, (56, 76, 148), (190, 106, 136), (255, 138, 78)),
    (5, (76, 116, 188), (198, 156, 178), (255, 188, 118)),
    (12, (66, 142, 222), (126, 188, 238), (200, 228, 250)),
    (30, (46, 126, 228), (106, 176, 243), (180, 220, 252)),
    (90, (38, 116, 228), (96, 170, 243), (174, 218, 252)),
]
AMBIENT = [
    (-90, (0.44, 0.50, 0.82)),
    (-18, (0.44, 0.50, 0.82)),
    (-8, (0.50, 0.46, 0.76)),
    (-2, (0.66, 0.50, 0.56)),
    (3, (0.92, 0.70, 0.60)),
    (10, (0.98, 0.92, 0.86)),
    (25, (1.0, 1.0, 1.0)),
    (90, (1.0, 1.0, 1.0)),
]
CLOUD = [  # lit, shade
    (-90, (150, 156, 222), (54, 60, 124)),
    (-10, (170, 136, 196), (66, 56, 120)),
    (-3, (246, 150, 136), (106, 72, 116)),
    (2, (255, 204, 156), (178, 120, 136)),
    (8, (255, 244, 230), (196, 190, 206)),
    (20, (255, 255, 255), (190, 206, 232)),
    (90, (255, 255, 255), (190, 206, 232)),
]
SUN_COL = [  # disc, glow
    (-5, (255, 110, 60), (255, 116, 76)),
    (0, (255, 150, 80), (255, 158, 98)),
    (8, (255, 222, 152), (255, 208, 148)),
    (25, (255, 250, 222), (255, 244, 214)),
    (90, (255, 252, 236), (255, 250, 230)),
]
FOG = [(-90, 0.30), (-12, 0.36), (-4, 0.70), (2, 0.66), (8, 0.28), (16, 0.04), (90, 0.0)]

PINK = [(150, 56, 92), (198, 92, 128), (232, 134, 166), (250, 176, 200), (255, 214, 228), (255, 240, 246)]
BARK = (88, 58, 42)
GRASS = [(20, 54, 38), (30, 78, 52), (46, 112, 68), (78, 152, 88), (132, 196, 120)]
LOG = [(92, 58, 36), (128, 84, 52), (156, 108, 68)]
ROOF = [(70, 34, 34), (112, 48, 44), (146, 66, 54)]
STONE = [(78, 80, 88), (112, 114, 122), (146, 148, 154)]
LAMP = (255, 200, 112)
FIREFLY = (214, 255, 120)


# ---------------------------------------------------------------- scene
class Scene:
    LEFT = [(0, 136), (40, 137), (78, 139), (108, 144), (126, 152), (140, 166), (150, 186), (154, 200)]
    RIGHT = [(258, 200), (264, 184), (276, 168), (294, 158), (322, 152), (360, 149), (400, 148)]

    def __init__(self, local_dt, lat, lon, label):
        self.local = local_dt
        self.label = label
        utc = local_dt.astimezone(timezone.utc)
        decl, ha = solar(utc, lon)
        self.alt, self.ha, self.pm = altitude(lat, decl, ha), ha, ha > 0
        max_alt = 90 - abs(lat - math.degrees(decl))
        self.sun_xy = body_screen(ha, rise_ha(lat, decl), self.alt, max_alt)

        jd = utc.timestamp() / 86400 + 2440587.5
        self.age = (jd - 2451550.1) % SYNODIC
        ph = TAU * self.age / SYNODIC
        self.illum = (1 - math.cos(ph)) / 2
        m_ha = ((ha - self.age / SYNODIC * 360) + 180) % 360 - 180
        m_decl = decl * math.cos(ph)
        self.moon_alt = altitude(lat, m_decl, m_ha)
        self.moon_xy = body_screen(m_ha, rise_ha(lat, m_decl), self.moon_alt,
                                   90 - abs(lat - math.degrees(m_decl)))

        a = self.alt
        self.sky_top, self.sky_mid, self.sky_hor = interp_table(SKY_PM if self.pm else SKY_AM, a)
        amb = np.array(interp_table(AMBIENT, a)[0])
        self.night = clamp((-a - 3) / 12)
        self.dark = clamp((-a + 3) / 8)
        moon_up = clamp(self.moon_alt / 12)
        amb = amb + 0.14 * self.illum * moon_up * self.night * np.array((0.8, 0.9, 1.0))
        self.amb = amb
        self.cloud_lit, self.cloud_shade = interp_table(CLOUD, a)
        self.sun_disc, self.sun_glow = interp_table(SUN_COL, a)
        self.fog = interp_table(FOG, a)[0]

        # key light: the sun by day, the moon by night
        if a > -3:
            self.direct = clamp((a + 3) / 12)
            self.dcol = np.array(self.sun_glow) / 255.0
            lx_src = self.sun_xy[0]
        else:
            self.direct = 0.7 * self.illum * moon_up * self.night
            self.dcol = np.array((0.7, 0.8, 1.0))
            lx_src = self.moon_xy[0]
        self.lx = clamp((lx_src - W / 2) / (W * 0.4), -1, 1)

        day = local_dt.date().toordinal()
        self.cloud_cover = 0.14 + 0.26 * hsh(day, 3)   # daily weather: share of sky with cloud
        self.nz = Noise(day % 997 + 5)
        self.nz_fixed = Noise(77)

    # ---- lighting
    def light(self, base, n=0.0):
        base = np.asarray(base, dtype=float)
        n = np.asarray(n, dtype=float)
        if n.ndim:
            n = n[..., None]
        hi = np.maximum(n, 0) * self.direct * 0.45
        sh = 1 + 0.3 * np.minimum(n, 0)
        return base * (self.amb + self.dcol * hi) * sh

    def bloom(self, base, n=0.0):
        """Blossoms stay luminous pink under moonlight, like an anime night."""
        lit = self.light(base, n)
        g = 0.6 * self.night
        return lit + (np.asarray(base, dtype=float) * np.array((0.98, 0.9, 1.04)) - lit) * g

    def phase(self):
        return sun_phase(self.alt, self.ha)

    @staticmethod
    def curve(pts, x):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(1, x1 - x0)
        return None

    # ================================================================ static layers
    def build(self):
        self._build_sky()
        self._build_mountains()
        self._build_ground()
        self._build_cabin()
        self._build_tree()
        self._build_grass()
        self._build_sprites()

    def _build_sky(self):
        f = np.clip(YY / (HOR - 1), 0, 1)
        fq = np.floor(f * 48 + BAYER) / 48
        top, mid, hor = (np.array(c, dtype=float) for c in (self.sky_top, self.sky_mid, self.sky_hor))
        img = np.where((fq < 0.55)[..., None], vmix(top, mid, np.clip(fq / 0.55, 0, 1)),
                       vmix(mid, hor, np.clip((fq - 0.55) / 0.45, 0, 1)))

        sx, sy = self.sun_xy
        near = clamp(1 - abs(self.alt) / 14)
        g = (np.exp(-(((XX - sx) ** 2) + ((YY - min(sy, SUN_LINE + 8)) * 1.5) ** 2) / (2 * 70.0 ** 2))
             * (near * 0.85 + clamp(self.alt / 40) * 0.3))
        g += (np.exp(-((YY - SUN_LINE - 10) / 34) ** 2) * np.exp(-((XX - sx) / 220) ** 2)
              * clamp(1 - abs(self.alt + 1) / 9) * 0.6)
        g = np.floor(np.clip(g, 0, 0.92) * 14 + BAYER) / 14
        img = vmix(img, self.sun_glow, g)

        # Milky Way + stars
        self.stars = None
        if self.night > 0:
            d = np.abs((YY - 18) - (XX * 0.22))
            band = np.exp(-(d / 26) ** 2) * self.nz_fixed.fbm(XX * 0.035, YY * 0.05, 4)
            band = np.floor(np.clip(band * 1.3 - 0.25, 0, 1) * 6 + BAYER) / 6
            tint = vmix(np.array((120, 120, 210.0)), np.array((214, 150, 220.0)),
                        np.clip(self.nz_fixed(XX * 0.02 + 9, YY * 0.02), 0, 1))
            img = vmix(img, tint, band * 0.42 * self.night * (YY < HOR))
            r = random.Random(42)
            st = []
            for i in range(760):
                if i < 480:
                    x, y = r.uniform(0, W - 1), r.uniform(0, HOR - 14)
                else:  # concentrated along the band
                    x = r.uniform(0, W - 1)
                    y = 18 + x * 0.22 + r.gauss(0, 12)
                    if not 0 <= y < HOR - 14:
                        continue
                b0 = r.random() ** 1.8
                col = r.choice([(255, 255, 255), (255, 255, 255), (200, 218, 255), (255, 228, 196), (255, 200, 236)])
                st.append((x, y, b0, r.choice([1, 2, 3]), r.random(), col))
            self.stars = st

        # sun
        if self.alt > -4:
            r_s = 8.5
            sq = 0.82 if self.alt < 3 else 1.0
            d = np.hypot(XX - sx, (YY - sy) / sq)
            core = np.array((255, 252, 240), dtype=float)
            disc = d <= r_s
            img[disc] = vmix(np.broadcast_to(core, img.shape)[disc], self.sun_disc, (d[disc] / r_s) ** 2)
            ring = (d > r_s) & (d < r_s + 4)
            a = np.floor((1 - (d - r_s) / 4) * 3 + BAYER) / 3 * 0.6
            img[ring] = vmix(img[ring], self.sun_glow, a[ring])
        # moon
        if self.moon_alt > -2:
            self._moon(img)
        self.sky = img

    def _moon(self, img):
        mx, my = self.moon_xy
        r = 9.5
        vis = clamp((self.moon_alt + 2) / 4) * (0.6 + 0.4 * self.night)
        k = math.cos(TAU * self.age / SYNODIC)
        waxing = self.age < SYNODIC / 2
        if self.night > 0.2:   # halo
            d = np.hypot(XX - mx, YY - my)
            s = (0.35 + 0.65 * self.illum) * self.night * (d > r)
            g = (np.exp(-(d / 16) ** 2) * 0.55 + np.exp(-(d / 60) ** 2) * 0.28) * s
            g = np.floor(np.clip(g, 0, 0.9) * 12 + BAYER) / 12
            img[:] = vmix(img, (196, 206, 250), g)
        lit_c = np.array((255, 252, 236))
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                if math.hypot(dx, dy) > r:
                    continue
                x, y = int(round(mx + dx)), int(round(my + dy))
                if not (0 <= x < W and 0 <= y < HOR):
                    continue
                nx, ny = dx / r, dy / r
                edge = k * math.sqrt(max(0, 1 - ny * ny))
                lit = nx > edge if waxing else nx < -edge
                if lit:
                    mare = self.nz_fixed(dx * 0.45 + 40, dy * 0.45 + 40)
                    c = lit_c * (0.84 if mare > 0.62 else 0.94 if mare > 0.5 else 1.0) * (1 - 0.12 * (nx * nx + ny * ny))
                    img[y, x] = img[y, x] + (c - img[y, x]) * vis
                elif self.night > 0.5:
                    img[y, x] = img[y, x] * 0.9 + np.array((120, 130, 190)) * 0.1

    def _ridged(self, x, sc, seed_y, oct_=5):
        s, amp, f, norm = 0.0, 0.5, sc, 0.0
        for o in range(oct_):
            n = self.nz_fixed(x * f + o * 13.1, np.full_like(x, seed_y + o * 5.3))
            s = s + amp * (1 - np.abs(2 * n - 1)) ** 2
            norm += amp
            amp *= 0.5
            f *= 2.1
        return s / norm

    def _build_mountains(self):
        col = np.zeros((H, W, 3))
        alpha = np.zeros((H, W), dtype=bool)
        hor = np.array(self.sky_hor)
        x = np.arange(W, dtype=float)
        lx = self.lx
        rock = self.nz_fixed.fbm((XX + YY * 0.5) * 0.07, (YY - XX * 0.3) * 0.07, 5)
        gx = np.zeros_like(rock)
        gx[:, 1:-1] = rock[:, 2:] - rock[:, :-2]
        kern = np.ones(9) / 9

        def layer(ridge, base_col, haze, snow_y=None, tex=0.0, forest=False):
            rr = ridge[None, :]
            m = (YY >= rr) & (YY < HOR)
            dr = np.zeros(W)
            dr[1:-1] = ridge[2:] - ridge[:-2]
            dr = np.convolve(np.pad(dr, 4, mode="edge"), kern, mode="valid")
            depth = YY - rr
            face = np.clip(dr * 0.45, -1, 1)[None, :] * np.exp(-np.clip(depth, 0, None) / 45)
            n = np.clip((face + gx * 5) * lx + 0.12, -1, 1)
            n = np.floor(n * 4 + BAYER) / 4
            base = np.array(base_col, dtype=float) * (1 + (rock - 0.5) * tex)[..., None]
            base = base * (1 - np.clip(depth, 0, 40)[..., None] * 0.006)
            if forest:
                dots = self.nz_fixed(XX * 0.7, YY * 0.9) > 0.58
                base = np.where(dots[..., None], base * 0.78, base)
            if snow_y is not None:
                sn = (YY < snow_y + (rock - 0.5) * 18) & (depth < 32)
                base = np.where(sn[..., None], np.array((228, 234, 246)), base)
            c = self.light(base, n)
            hz = haze + 0.14 * smooth(0, 60, depth)
            c = vmix(c, hor, np.clip(hz, 0, 0.85))
            col[m] = c[m]
            alpha[m] = True

        far = 114 - 82 * self._ridged(x, 0.0052, 25.5) ** 1.15
        layer(far, (104, 114, 146), 0.26, snow_y=72, tex=0.35)
        mid = 120 - 34 * self._ridged(x, 0.009, 9.0, 4)
        layer(mid, (60, 86, 98), 0.18, tex=0.4, forest=True)
        near = 124 - 6 * self.nz_fixed.fbm(x * 0.02, np.full(W, 3.3), 3)
        layer(near, (30, 58, 44), 0.12, tex=0.2, forest=True)

        # pine line on the far shore
        r = random.Random(5)
        px = 0.0
        while px < W:
            hgt = r.randint(6, 17)
            bx = int(px)
            by = int(near[min(W - 1, bx)]) + 3
            for j in range(hgt):
                yy = by - hgt + j
                hw = int((j / hgt) * hgt * 0.3 + (1 if j % 3 == 2 else 0))
                for dx in range(-hw, hw + 1):
                    xx = bx + dx
                    if 0 <= xx < W and 0 <= yy < HOR:
                        side = dx * lx
                        n = 0.6 if side > 0 and abs(dx) >= hw - 1 else -0.3 if side < 0 else 0.0
                        c = self.light((30 + 10 * (j % 3 == 0), 62, 46), n)
                        col[yy, xx] = c + (hor - c) * 0.10
                        alpha[yy, xx] = True
            px += r.uniform(2.0, 4.5)
        col[HOR - 1, :] = self.light((24, 40, 36)) * 0.9 + hor * 0.1
        alpha[HOR - 1, :] = True
        self.mcol, self.malpha = col, alpha

    def _build_ground(self):
        col = np.zeros((H, W, 3))
        alpha = np.zeros((H, W), dtype=bool)
        tex = self.nz_fixed.fbm(XX * 0.09, YY * 0.14, 4)
        speck = self.nz_fixed(XX * 0.9 + 50, YY * 0.9)
        self.ground_top = {}
        for side, pts in (("L", self.LEFT), ("R", self.RIGHT)):
            for x in range(W):
                top = self.curve(pts, x)
                if top is None:
                    continue
                top = int(round(top))
                if top >= H:
                    continue
                self.ground_top[(side, x)] = top
                ys = np.arange(top, H)
                d = ys - top
                g = tex[ys, x]
                idx = np.clip((g - 0.12) * 5.0 - d * 0.04, 0, 3.99).astype(int)
                c = np.array([GRASS[i] for i in idx], dtype=float)
                c[d == 0] = GRASS[4] if hsh(x, 1) > 0.5 else GRASS[3]
                c[d == 1] = GRASS[3]
                c[speck[ys, x] > 0.78] *= 0.78
                strokes = np.array([hsh(x, (yy + (x % 3)) // 3, 17) > 0.86 for yy in ys])
                c[strokes] = c[strokes] * 1.18
                c *= (1 - np.clip(d, 0, 60) * 0.004)[:, None]
                ya = self.curve(pts, min(W - 1, x + 1))
                yb = self.curve(pts, max(0, x - 1))
                slope = (ya if ya is not None else top) - (yb if yb is not None else top)
                n = np.clip(slope * 0.35 * self.lx + 0.15, -1, 1) * np.exp(-d / 10)
                col[ys, x] = self.light(c, n)
                alpha[ys, x] = True
        # wet rocks along each waterline
        for side, sgn in (("L", 1), ("R", -1)):
            for y in range(HOR, H):
                xs_ = [x for (s, x), top in self.ground_top.items() if s == side and top <= y]
                if not xs_:
                    continue
                xe = max(xs_) if sgn > 0 else min(xs_)
                for k in range(4):
                    xx = xe - sgn * k
                    if 0 <= xx < W and alpha[y, xx]:
                        sh = STONE[1] if hsh(xx, y) > 0.5 else STONE[0]
                        col[y, xx] = self.light(sh, 0.3 * self.lx * sgn) * (0.85 if k == 0 else 1.0)
        # stones on the left bank
        for (sx, sy, rr) in ((98, 143, 3.2), (103, 144, 2.2), (20, 138, 2.5)):
            for dy in range(-4, 2):
                for dx in range(-4, 5):
                    if math.hypot(dx, dy * 1.4) <= rr:
                        n = (dx * self.lx - dy) / rr * 0.5
                        col[sy + dy, sx + dx] = self.light(STONE[2] if n > 0.2 else STONE[1], n)
                        alpha[sy + dy, sx + dx] = True
        self.gcol, self.galpha = col, alpha
        self.flowers = []
        for (s, x), top in self.ground_top.items():
            r = hsh(x, 33 if s == "L" else 34)
            if s == "L" and 4 <= x <= 120 and r > 0.9:
                self.flowers.append((x, top - 1, r))
            if s == "R" and 284 <= x <= 396 and not 312 <= x <= 360 and r > 0.92:
                self.flowers.append((x, top - 1, r))

    def _build_cabin(self):
        """Log cabin, dock and lantern into the ground layer."""
        col, alpha = self.gcol, self.galpha
        lx = self.lx

        def put(x, y, c, n=0.0):
            if 0 <= x < W and 0 <= y < H:
                col[y, x] = self.light(c, n)
                alpha[y, x] = True

        x0, base, w, hgt = 316, 151, 40, 19
        for y in range(base - hgt, base):
            k = (base - 1 - y) % 3
            for x in range(x0, x0 + w):
                c = LOG[2] if k == 2 else LOG[1] if k == 1 else LOG[0]
                if hsh(x // 5, y // 3, 4) > 0.8:
                    c = tuple(v * 0.88 for v in c)
                put(x, y, c, 0.15 * lx)
            for x in (x0 - 1, x0 + w):
                put(x, y, LOG[2] if k == 1 else LOG[0], 0.3)
        # gable roof
        peak = base - hgt - 15
        cx = x0 + w / 2
        for y in range(peak, base - hgt + 1):
            half = (y - peak) / 15 * (w / 2 + 4)
            for x in range(int(cx - half), int(cx + half) + 1):
                row = (y - peak) % 3
                left = x < cx
                n = (-lx if left else lx) * 0.6
                lit_side = (left and lx < 0) or (not left and lx > 0)
                c = ROOF[0] if row == 0 else ROOF[2] if lit_side else ROOF[1]
                if abs(x - (cx - half)) < 1 or abs(x - (cx + half)) < 1:
                    c = ROOF[0]
                put(x, y, c, n)
        # chimney
        self.chimney = (x0 + w - 9, peak - 3)
        for y in range(peak - 2, peak + 9):
            for x in range(x0 + w - 11, x0 + w - 7):
                put(x, y, STONE[2] if (x + y // 2) % 3 == 0 else STONE[1], 0.3 * lx)
        # door
        for y in range(base - 12, base):
            for x in range(x0 + 6, x0 + 13):
                c = LOG[0] if x in (x0 + 6, x0 + 12) or y == base - 12 else (70, 44, 28)
                put(x, y, c)
        put(x0 + 11, base - 6, (210, 180, 90), 0.5)
        # window frames (glass drawn per frame)
        self.windows = []
        for wx in (x0 + 18, x0 + 29):
            wy = base - 13
            for y in range(wy - 1, wy + 8):
                for x in range(wx - 1, wx + 8):
                    put(x, y, LOG[0])
            self.windows.append((wx, wy, 7, 7))
        for x in range(x0 + 4, x0 + 15):
            put(x, base, STONE[1], 0.2)
        # dock
        dy = 158
        for x in range(236, 296):
            put(x, dy, LOG[2] if (x // 4) % 2 else LOG[1], 0.4)
            put(x, dy + 1, LOG[0])
        self.posts = [238, 252, 266, 280]
        for x in self.posts:
            for y in range(dy + 2, dy + 9):
                put(x, y, (60, 40, 28))
        # lantern post at the dock end
        self.lantern = (240, dy - 11)
        for y in range(dy - 9, dy):
            put(240, y, (60, 44, 32))
        for (ddx, ddy) in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1), (0, -2)):
            put(240 + ddx, dy - 11 + ddy, (40, 36, 36))

    # ---- tree
    def _build_tree(self):
        r = random.Random(21)
        self.tree_base = (66, 139)
        segs, tips = [], []

        def grow(x, y, ang, ln, th, depth):
            x1, y1 = x + math.cos(ang) * ln, y + math.sin(ang) * ln
            segs.append((x, y, x1, y1, th))
            if depth == 0 or ln < 4:
                tips.append((x1, y1))
                return
            n = 2 if r.random() < 0.65 else 3
            for i in range(n):
                s = r.uniform(0.3, 0.62)
                a = ang + (s if i == 0 else -s if i == 1 else r.uniform(-0.15, 0.15))
                grow(x1, y1, a, ln * r.uniform(0.68, 0.8), max(1.0, th * 0.66), depth - 1)
            if depth <= 3:
                tips.append((x1, y1))

        grow(*self.tree_base, -math.pi / 2 - 0.06, 26, 9, 6)
        lx = self.lx
        pix = {}
        for (x0, y0, x1, y1, th) in segs:
            L = max(abs(x1 - x0), abs(y1 - y0))
            steps = int(L * 2) + 1
            nxv, nyv = (y1 - y0), -(x1 - x0)
            nl = math.hypot(nxv, nyv) or 1
            nxv, nyv = nxv / nl, nyv / nl
            rad = th / 2
            R = int(math.ceil(rad))
            for i in range(steps + 1):
                f = i / steps
                cx, cy = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        if dx * dx + dy * dy > rad * rad + 0.35:
                            continue
                        px, py = int(round(cx + dx)), int(round(cy + dy))
                        u = (dx * nxv + dy * nyv) / max(rad, 0.5)
                        n = clamp(u * (1 if nxv < 0 else -1) * lx * 0.9 + 0.1, -1, 1) if th > 1.5 else 0.0
                        bark = 0.82 if hsh(px, py // 2, 8) > 0.72 else 1.0
                        pix[(px, py)] = (np.array(BARK) * bark, n)
        bx, by = self.tree_base
        for dx in range(-8, 9):
            hh = int(max(0, 3 - abs(dx) * 0.45))
            for j in range(hh + 1):
                pix[(bx + dx, by - j)] = (np.array(BARK) * (0.9 if dx * lx < 0 else 1.05), 0.0)
        ks = list(pix)
        self.trunk_x = np.array([k[0] for k in ks], dtype=float)
        self.trunk_y = np.array([k[1] for k in ks], dtype=float)
        self.trunk_c = np.array([self.light(pix[k][0], pix[k][1]) for k in ks])

        clusters = []
        for (tx, ty) in tips:
            for _ in range(2):
                clusters.append((tx + r.uniform(-3, 3), ty + r.uniform(-3, 2), r.uniform(4.0, 7.0)))
        for (x0, y0, x1, y1, th) in segs:
            if th <= 3.5 and r.random() < 0.6:
                clusters.append(((x0 + x1) / 2 + r.uniform(-2, 2), (y0 + y1) / 2 + r.uniform(-2, 2),
                                 r.uniform(4.0, 6.0)))
        clusters.sort(key=lambda c: -c[1])
        ox_l, oy_l, col_l, cid_l = [], [], [], []
        for ci, (cx, cy, rad) in enumerate(clusters):
            R = int(rad) + 1
            for dy in range(-R, R + 1):
                for dx in range(-R, R + 1):
                    d = math.hypot(dx, dy * 1.12) / rad
                    nn = hsh(dx, dy, ci * 31 + 7)
                    if d > 1 - 0.25 * nn:
                        continue
                    shade = (dx * lx - dy * 0.9) / (rad * 1.2) + 0.45 - 0.45 * d + 0.3 * (nn - 0.5)
                    idx = int(clamp((shade + 0.25) * 4.2, 0, 5))
                    ox_l.append(dx)
                    oy_l.append(dy)
                    col_l.append(self.bloom(PINK[idx], shade * 0.5))
                    cid_l.append(ci)
        rr = random.Random(3)
        self.cl_ph = np.array([rr.random() * TAU for _ in clusters])
        self.cl_cy = np.array([c[1] for c in clusters])
        self.cl_cx = np.array([c[0] for c in clusters])
        self.bl_cid = np.array(cid_l)
        self.bl_ox = np.array(ox_l, dtype=float)
        self.bl_oy = np.array(oy_l, dtype=float)
        self.bl_c = np.array(col_l)
        self.bl_shadow = self.bloom(PINK[0], -0.6) * 0.8
        self._build_lanterns(clusters)
        self.clusters = clusters
        self.tree_h = self.tree_base[1] - min(c[1] - c[2] for c in clusters)

    def _build_lanterns(self, clusters):
        bx = self.tree_base[0]
        low = sorted(clusters, key=lambda c: -(c[1] + c[2]))
        picks = []
        for (cx, cy, rad) in low:
            if abs(cx - bx) < 8 or cx < 8 or cx > 140:
                continue
            if all(abs(cx - p[0]) >= 15 for p in picks):
                picks.append((cx, cy, rad))
            if len(picks) == 4:
                break
        self.lanterns = []
        for i, (cx, cy, rad) in enumerate(picks):
            x = int(round(cx))
            top = int(round(cy + rad * 0.55))
            self.lanterns.append((x, int(round(cy)), top + 2 + (i % 2) * 2, i))

    def _lanterns(self, img, t):
        lit = self.dark > 0.2
        for (x, y0, y1, i) in self.lanterns:
            sw = float(self.sway(y0, t)) + 0.6 * math.sin(TAU * t / F * 2 + i)
            xs = x + round(sw)
            for y in range(y0, y1):
                blend(img, [y], [x + round(sw * (y - y0) / max(1, y1 - y0))], (40, 30, 30), 0.7)
            flick = 0.88 + 0.12 * math.sin(TAU * (3 * t / F) + i * 1.7)
            if lit:
                rad = 10
                sl = (slice(max(0, y1 + 3 - rad), y1 + 3 + rad), slice(max(0, xs - rad), xs + rad + 1))
                dd = np.hypot(XX[sl] - xs, (YY[sl] - y1 - 3) * 1.1)
                a = np.clip(1 - dd / rad, 0, 1) ** 1.5 * 0.5 * self.dark * flick
                a = np.floor(a * 8 + BAYER[sl]) / 8
                img[sl] = vmix(img[sl], (255, 150, 90), a)
            body = (255, 136, 72) if lit else self.light((196, 52, 44), 0.2)
            hi = (255, 214, 140) if lit else self.light((232, 96, 72), 0.4)
            cap = self.light((40, 30, 30))
            blend(img, [y1, y1], [xs, xs + 1], cap, 1.0)
            for dy in range(1, 6):
                w = 1 if dy in (1, 5) else 2
                for dx in range(-w + 1, w + 1):
                    c = hi if (dx == 0 and 2 <= dy <= 4) else body
                    if lit:
                        c = np.array(c) * flick
                    blend(img, [y1 + dy], [xs + dx], c, 1.0)
            blend(img, [y1 + 6, y1 + 6], [xs, xs + 1], cap, 1.0)
            blend(img, [y1 + 7], [xs], (255, 200, 120) if lit else (200, 60, 50), 0.8)

    def sway(self, y, t):
        k = np.clip((self.tree_base[1] - np.asarray(y, dtype=float)) / self.tree_h, 0, 1) ** 1.6
        ph = TAU * t / F
        return k * (1.6 * math.sin(ph) + 0.5 * math.sin(2 * ph + 1.0))

    # ---- grass blades
    def _build_grass(self):
        bx, by, bh, bph, bc0, bc1 = [], [], [], [], [], []
        for (side, x), top in self.ground_top.items():
            if side == "R" and 312 <= x <= 360:
                continue
            if top >= H - 2:
                continue
            for k in range(2):
                if hsh(x, k, 21) < 0.45:
                    continue
                h = 2 + int(hsh(x, k, 22) * 5)
                bx.append(x + 0.5 * k)
                by.append(top)
                bh.append(h)
                bph.append(hsh(x, k, 23) * TAU)
                bc0.append(self.light(GRASS[2], 0.0))
                bc1.append(self.light(GRASS[4] if hsh(x, k, 24) > 0.4 else GRASS[3], 0.4 * self.lx))
        self.blade = (np.array(bx), np.array(by, dtype=float), np.array(bh), np.array(bph),
                      np.array(bc0), np.array(bc1))

    def _build_sprites(self):
        r = random.Random(99)
        self.petals = []
        for i in range(56):
            cx, cy, rad = r.choice(self.clusters)
            self.petals.append(dict(
                x0=cx + r.uniform(-rad, rad), y0=cy + r.uniform(-rad * 0.4, rad * 0.5),
                k=r.choice([1, 1, 2]), off=r.random(), drift=r.uniform(20, 70),
                wob=r.uniform(1.5, 4), wph=r.random(), fall=r.uniform(40, 75),
                col=self.bloom(r.choice([PINK[2], PINK[3], PINK[3], PINK[4]]), 0.3)))
        self.flies = [(r.uniform(4, 150) if i % 3 else r.uniform(270, 396), r.uniform(112, 160),
                       r.uniform(3, 10), r.uniform(2, 6), r.choice([1, 2]), r.choice([1, 2, 3]),
                       r.uniform(0, TAU)) for i in range(28)]

    # ================================================================ per frame
    def render(self, t):
        img = self.sky.copy()

        if self.stars:
            for (x, y, b0, k, p, col) in self.stars:
                b = self.night * (0.25 + 0.75 * b0) * (0.62 + 0.38 * math.sin(TAU * (k * t / F + p)))
                if b < 0.12:
                    continue
                xi, yi = int(x), int(y)
                img[yi, xi] = img[yi, xi] + (np.array(col) - img[yi, xi]) * min(1, b * 1.3)
                if b0 > 0.8 and b > 0.55:
                    blend(img, [yi, yi, yi - 1, yi + 1], [xi - 1, xi + 1, xi, xi], col, 0.35 * b)
            if self.night > 0.6 and 10 <= t < 22:
                p = (t - 10) / 12
                x0, y0 = 300 - p * 110, 14 + p * 34
                for j in range(12):
                    a = (1 - j / 12) * (1 - abs(p - 0.5) * 1.4)
                    blend(img, [y0 - j * 0.31], [x0 + j], (255, 255, 240), max(0, a))

        self._clouds(img, t)
        img[self.malpha] = self.mcol[self.malpha]

        if self.alt > 3:  # a small flock crossing once per loop
            for i in range(5):
                bx = (-30 + (t / F) * (W + 60) + [0, -9, -16, -7, -22][i]) % (W + 60) - 30
                by = 52 + [0, -4, 3, 6, -2][i] + 2.5 * math.sin(TAU * (t / F) * 2 + i)
                fr = (t + i * 2) % 6
                if fr < 2:
                    pts = [(-3, -2), (-2, -1), (-1, 0), (0, 0), (1, 0), (2, -1), (3, -2)]
                elif fr < 4:
                    pts = [(-3, 0), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (3, 0)]
                else:
                    pts = [(-3, 1), (-2, 1), (-1, 0), (0, 0), (1, 0), (2, 1), (3, 1)]
                blend(img, [by + p[1] for p in pts], [bx + p[0] for p in pts], (34, 34, 46), 0.9)

        self._lake(img, t)
        self._mist(img, t)
        img[self.galpha] = self.gcol[self.galpha]
        self._cabin_live(img, t)
        self._grass(img, t)
        self._tree(img, t)
        self._lanterns(img, t)
        self._petals(img, t)
        self._fireflies(img, t)
        return img

    CY0, CY1 = 6, 104

    def _cloud_density(self, t):
        y0, y1 = self.CY0, self.CY1
        ys, xs = YY[y0:y1], XX[y0:y1]
        offs = [loop_off(t, 0.10, 1, 0.0), loop_off(t, 0.07, 1, 2.0),
                loop_off(t, 0.05, 2, 4.0), loop_off(t, 0.04, 3, 1.0)]
        sx, sy = 0.0085, 0.026
        prof = smooth(y0, y0 + 18, ys) * (1 - smooth(70, y1, ys))
        d = self.nz.fbm(xs * sx, ys * sy, 4, offs) - (1 - prof) * 0.35
        lxp = -self.lx * 5
        d_l = self.nz.fbm((xs - lxp) * sx, (ys - 4) * sy, 4, offs) - (1 - prof) * 0.35
        return d, d_l

    def _clouds(self, img, t):
        y0, y1 = self.CY0, self.CY1
        ys, xs = YY[y0:y1], XX[y0:y1]
        d, d_l = self._cloud_density(t)
        if not hasattr(self, "cloud_thr"):
            self.cloud_thr = float(np.quantile(d, 1 - self.cloud_cover)) - 0.04
        thr = self.cloud_thr
        a = smooth(thr, thr + 0.13, d)
        if a.max() <= 0:
            return
        lit = np.clip(0.55 + (d - d_l) * 9, 0, 1)
        lit = np.floor(lit * 4 + BAYER[y0:y1]) / 4
        col = vmix(np.array(self.cloud_shade, dtype=float), self.cloud_lit, np.clip(lit, 0, 1))
        sxp, syp = self.sun_xy
        if self.alt > -3:
            near = np.exp(-((xs - sxp) ** 2 + (ys - syp) ** 2) / (2 * 55.0 ** 2))
            edge = (a > 0.05) & (a < 0.55)
            col = np.where(edge[..., None], vmix(col, self.sun_glow, near * 0.8), col)
        elif self.moon_alt > -2 and self.night > 0.2:   # moonlit silver lining
            mxp, myp = self.moon_xy
            near = np.exp(-((xs - mxp) ** 2 + (ys - myp) ** 2) / (2 * 45.0 ** 2)) * (0.4 + 0.6 * self.illum)
            edge = (a > 0.05) & (a < 0.6)
            col = np.where(edge[..., None], vmix(col, (226, 230, 255), near * 0.85), col)
            col = vmix(col, (190, 196, 240), near * 0.25)
        aq = np.floor(a * 4 + BAYER[y0:y1]) / 4
        cover = 0.96 - 0.12 * self.night
        img[y0:y1] = vmix(img[y0:y1], col, aq * cover)

    def _lake(self, img, t):
        rows = H - HOR
        ys, xs = YY[HOR:], XX[HOR:]
        d = ys - HOR
        o1 = loop_off(t, 1.0, 1, 0.0)
        o2 = loop_off(t, 0.8, 2, 1.5)
        n1 = self.nz_fixed(xs * 0.03 + o1[0], d * 0.42 + o1[1])
        n2 = self.nz_fixed(xs * 0.09 + 30 - o2[0], d * 0.9 + 10 + o2[1])
        dx = (n1 - 0.5) * (2.0 + d * 0.16) + (n2 - 0.5) * 2.0
        sy = HOR - 1 - d + (n2 - 0.5) * 1.6
        sxi = np.clip(np.round(xs + dx), 0, W - 1).astype(int)
        syi = np.clip(np.round(sy), 0, HOR - 1).astype(int)
        refl = img[syi, sxi]
        deep = np.array(mix(self.sky_top, (6, 24, 38), 0.62)) * self.amb
        fres = (0.80 - 0.42 * (d / rows))[..., None]
        lake = refl * fres + deep * (1 - fres)
        o3 = loop_off(t, 1.2, 1, 3.0)
        hn = self.nz_fixed(xs * 0.13 + 60 + o3[0], d * 0.75 + o3[1])
        hi = (hn > 0.72 - 0.06 * d / rows) & (d % 2 == 0)
        lake = np.where(hi[..., None], vmix(lake, np.array(self.sky_hor) * 1.05, 0.35), lake)
        lake = np.where((hn < 0.2)[..., None], lake * 0.86, lake)
        bodies = []
        if self.alt > -1:
            bodies.append((self.sun_xy[0], self.sun_disc, 0.9))
        if self.moon_alt > 0 and self.night > 0.2:
            bodies.append((self.moon_xy[0], (236, 234, 214), 0.7 * (0.4 + 0.6 * self.illum)))
        o4 = loop_off(t, 1.5, 2, 0.7)
        for bx, bc, strength in bodies:
            width = 3 + d * 0.5
            dist = np.abs(xs - bx)
            g = self.nz_fixed(xs * 0.5 + 90 + o4[0], d * 1.3 + o4[1])
            m = (dist < width) & (g > 0.58 + 0.32 * dist / width)
            lake = np.where(m[..., None], vmix(lake, bc, strength), lake)
        img[HOR:] = lake
        for x in self.posts:
            for k in range(14):
                y = 167 + k
                wob = int(round((self.nz_fixed(k * 0.5 + o1[0], x * 0.1 + o1[1]) - 0.5) * 3))
                blend(img, [y], [x + wob], (40, 30, 24), 0.55 * (1 - k / 14))
        if self.dark > 0.2:
            lxp, lyp = self.lantern
            for y in range(162, H):
                w = 1 + (y - 162) * 0.18
                for x in range(int(lxp - w), int(lxp + w) + 1):
                    if hsh(x, y, t // 2) > 0.5 + 0.4 * abs(x - lxp) / w:
                        blend(img, [y], [x], LAMP, 0.7 * self.dark)
        if self.alt > 2:  # a fish jumps
            fx, fy = 206, 172
            if 16 <= t < 28:
                p = (t - 16) / 12
                x, y = fx + p * 10, fy - 13 * math.sin(math.pi * p)
                ang = math.cos(math.pi * p)
                body = [(0, 0), (1, -ang), (-1, ang), (2, -2 * ang)]
                blend(img, [y + b[1] for b in body], [x + b[0] for b in body], (200, 210, 220), 0.95)
            if 26 <= t < 31:
                for j in range(6):
                    a = TAU * j / 6
                    blend(img, [fy + 1 - abs(math.sin(a)) * (t - 25)], [fx + 10 + math.cos(a) * 2],
                          (230, 240, 250), 0.8)
            if 27 <= t < 58:
                rr = (t - 27) * 0.75
                fade = 0.6 * (1 - (t - 27) / 31)
                n = int(10 + rr * 6)
                ang = np.linspace(0, TAU, n, endpoint=False)
                blend(img, fy + 1 + np.sin(ang) * rr * 0.3, fx + 10 + np.cos(ang) * rr,
                      mix(self.sky_hor, (255, 255, 255), 0.4), fade)

    def _mist(self, img, t):
        if self.fog <= 0.02:
            return
        y0, y1 = HOR - 18, min(H, HOR + 34)
        ys, xs = YY[y0:y1], XX[y0:y1]
        o = loop_off(t, 0.6, 1, 0.3)
        n = self.nz_fixed.fbm(xs * 0.018 + o[0], ys * 0.12 + o[1], 3)
        prof = np.exp(-((ys - HOR - 3) / 11) ** 2)
        a = np.clip(prof * (n * 1.8 - 0.45) * self.fog, 0, 0.7)
        a = np.floor(a * 6 + BAYER[y0:y1]) / 6
        col = np.array(mix(self.sky_hor, (236, 236, 244), 0.3)) * np.clip(self.amb * 1.1, 0, 1)
        img[y0:y1] = vmix(img[y0:y1], col, a)

    def _cabin_live(self, img, t):
        lamp = self.dark > 0.2
        flick = 0.9 + 0.1 * math.sin(TAU * 3 * t / F)
        for (wx, wy, ww, wh) in self.windows:
            for y in range(wy, wy + wh):
                for x in range(wx, wx + ww):
                    mull = x == wx + ww // 2 or y == wy + wh // 2
                    if lamp:
                        warm = np.array(LAMP) * (flick * (1.0 - 0.15 * ((y - wy) / wh)))
                        img[y, x] = np.array((70, 44, 28)) * self.amb if mull else warm
                    else:
                        sky = np.array(mix(self.sky_hor, self.sky_top, 0.5))
                        img[y, x] = (np.array(LOG[0]) * self.amb if mull
                                     else sky * 0.75 + (40 if (x - wx + y - wy) % 5 == 0 else 0))
        if lamp:
            for (gx, gy, rad, s) in ((self.windows[0][0] + 3, self.windows[0][1] + 3, 16, 0.32),
                                     (self.windows[1][0] + 3, self.windows[1][1] + 3, 16, 0.32),
                                     (self.lantern[0], self.lantern[1], 13, 0.45)):
                sl = (slice(gy - rad, gy + rad), slice(gx - rad, gx + rad))
                dd = np.hypot(XX[sl] - gx, (YY[sl] - gy) * 1.2)
                a = np.clip(1 - dd / rad, 0, 1) ** 1.6 * s * self.dark * flick
                a = np.floor(a * 8 + BAYER[sl]) / 8
                img[sl] = vmix(img[sl], LAMP, a)
            blend(img, [self.lantern[1]], [self.lantern[0]], (255, 236, 170), 1.0)
        cx, cy = self.chimney
        colv = np.array((206, 206, 212)) * self.amb
        for i in range(8):
            p = (t / F + i / 8) % 1.0
            sx = cx + p * 26 + 2.0 * math.sin(TAU * (p * 1.5 + i * 0.37))
            sy = cy - p * 46
            r = 1.2 + p * 4.5
            a = 0.55 * (1 - p) ** 1.3
            x0, x1 = max(0, int(sx - r - 1)), min(W, int(sx + r + 2))
            y0, y1 = max(0, int(sy - r - 1)), min(H, int(sy + r + 2))
            if y1 <= y0 or x1 <= x0:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            dd = np.hypot(XX[sl] - sx, YY[sl] - sy) / r
            aa = np.clip(1 - dd, 0, 1) * 1.6 * a
            aa = (aa > BAYER[sl] * 0.9) * np.clip(aa, 0, 0.7)
            img[sl] = vmix(img[sl], colv, aa)

    def _grass(self, img, t):
        bx, by, bh, bph, c0, c1 = self.blade
        ph = TAU * t / F
        s = 1.4 * np.sin(2 * ph - bx * 0.045 + bph * 0.3) + 0.6 * np.sin(3 * ph + bx * 0.11 + bph)
        for j in range(7):
            m = bh > j
            if not m.any():
                break
            f = (j + 1) / bh[m]
            off = np.round(s[m] * f ** 1.5)
            col = c0[m] + (c1[m] - c0[m]) * np.clip(f, 0, 1)[:, None]
            blend(img, by[m] - 1 - j, bx[m] + off, col, 1.0)
        for (x, y, r) in self.flowers:
            c = (255, 236, 120) if r > 0.96 else (250, 250, 255) if r > 0.93 else (255, 170, 200)
            blend(img, [y - 1], [x], self.light(c, 0.3), 1.0)

    def _tree(self, img, t):
        sw = np.round(self.sway(self.trunk_y, t))
        xs = (self.trunk_x + sw).astype(int)
        ys = self.trunk_y.astype(int)
        m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        img[ys[m], xs[m]] = self.trunk_c[m]
        ph = TAU * t / F
        cl_dx = self.sway(self.cl_cy, t) + 0.7 * np.sin(2 * ph + self.cl_ph)
        ox = np.round(self.cl_cx[self.bl_cid] + cl_dx[self.bl_cid] + self.bl_ox).astype(int)
        oy = np.round(self.cl_cy[self.bl_cid] + self.bl_oy).astype(int)
        m = (ox + 1 >= 0) & (ox + 1 < W) & (oy + 1 >= 0) & (oy + 1 < H)
        img[oy[m] + 1, ox[m] + 1] = self.bl_shadow
        m = (ox >= 0) & (ox < W) & (oy >= 0) & (oy < H)
        img[oy[m], ox[m]] = self.bl_c[m]

    def _petals(self, img, t):
        gust = 6 * math.sin(TAU * t / F)
        for pt in self.petals:
            p = (pt["k"] * t / F + pt["off"]) % 1.0
            if p < 0.04:
                continue
            x = pt["x0"] + p * pt["drift"] + pt["wob"] * math.sin(TAU * (2 * p + pt["wph"])) + gust * p
            y = pt["y0"] + p * pt["fall"]
            top = self.ground_top.get(("L", int(round(x))))
            if top is not None and y >= top - 1:
                blend(img, [top - 1], [x], pt["col"], min(1.0, 2 * (1 - p)))
                continue
            if top is None and y >= HOR + 1:
                if y < H:
                    blend(img, [y], [x], pt["col"], 0.8)
                continue
            rot = int(p * 30 + pt["wph"] * 8) % 4
            shape = ([(0, 0), (1, 0)], [(0, 0)], [(0, 0), (0, 1)], [(0, 0), (1, 1)])[rot]
            blend(img, [y + s[1] for s in shape], [x + s[0] for s in shape], pt["col"], 1.0)

    def _fireflies(self, img, t):
        if self.dark < 0.25:
            return
        for (x0, y0, ax, ay, kx, ky, p0) in self.flies:
            x = x0 + ax * math.sin(TAU * kx * t / F + p0)
            y = y0 + ay * math.sin(TAU * ky * t / F + p0 * 1.7)
            b = 0.5 + 0.5 * math.sin(TAU * 2 * t / F + p0 * 3)
            if b * self.dark < 0.3:
                continue
            blend(img, [y], [x], FIREFLY, b)
            blend(img, [y, y, y - 1, y + 1], [x - 1, x + 1, x, x], FIREFLY, 0.35 * b)
            blend(img, [y - 1, y - 1, y + 1, y + 1], [x - 1, x + 1, x - 1, x + 1], FIREFLY, 0.12 * b)


# ---------------------------------------------------------------- clock overlay
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


def _font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def scrim_layer():
    """Soft dark backdrop in the top-right that keeps the clock readable on bright skies."""
    ow, oh = W * SCALE, H * SCALE
    yy, xx = np.mgrid[0:oh, 0:ow]
    scrim = np.exp(-(((xx - ow) / 300.0) ** 2 + ((yy - 10) / 120.0) ** 2)) * 70
    over = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    over.putalpha(Image.fromarray(scrim.astype(np.uint8)))
    return over


def text_layer(dt, label, phase):
    """Crisp anti-aliased clock with a soft shadow, drawn at full resolution (Inter, OFL)."""
    ow, oh = W * SCALE, H * SCALE
    hm = dt.strftime("%I:%M").lstrip("0")
    ampm = dt.strftime("%p")
    line2 = f"{label} · {phase.capitalize()}"
    line3 = dt.strftime("%A, %-d %B")
    f_time, f_ampm = _font("Inter-Bold.ttf", 60), _font("Inter-Bold.ttf", 26)
    f2, f3 = _font("Inter-SemiBold.ttf", 21), _font("Inter-SemiBold.ttf", 19)
    margin, top = 26, 16
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    w_hm = d0.textlength(hm, font=f_time)
    w_ap = d0.textlength(ampm, font=f_ampm)
    right = ow - margin

    def layout(draw, fill):
        x = right - w_ap
        base = top + 60
        draw.text((x, base), ampm, font=f_ampm, fill=fill, anchor="ls")
        draw.text((x - 8 - w_hm, base), hm, font=f_time, fill=fill, anchor="ls")
        draw.text((right, base + 12), line2, font=f2, fill=fill, anchor="ra")
        draw.text((right, base + 40), line3, font=f3, fill=fill, anchor="ra")

    shadow = Image.new("L", (ow, oh), 0)
    layout(ImageDraw.Draw(shadow), 255)
    shadow = shadow.filter(ImageFilter.GaussianBlur(3))
    over = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    over.putalpha(shadow.point(lambda v: int(v * 0.55)))
    over = over.transform(over.size, Image.AFFINE, (1, 0, -1, 0, 1, -2))
    txt = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    layout(ImageDraw.Draw(txt), (250, 250, 252, 255))
    over.alpha_composite(txt)
    return over


def encode_gif(idx, pal, fp):
    """idx: (frames, h, w) palette indices, 255 = transparent. Unchanged pixels are stored as
    transparent so each frame only carries what moved."""
    enc = idx.copy()
    enc[1:][idx[1:] == idx[:-1]] = 255
    pal = list(np.asarray(pal, dtype=np.uint8).reshape(-1)[: 255 * 3]) + [0, 0, 0]
    out = []
    for fr in enc:
        q = Image.new("P", (fr.shape[1], fr.shape[0]))
        q.frombytes(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        q.putpalette(pal)
        out.append(q)
    out[0].save(fp, format="GIF", save_all=True, append_images=out[1:], duration=DELAY, loop=0,
                transparency=255, disposal=1, optimize=False)


def corner_mask(rad=6):
    m = np.zeros((H, W), dtype=bool)
    for y in range(rad):
        for x in range(rad):
            if math.hypot(rad - x - 0.5, rad - y - 0.5) > rad:
                for (xx, yy) in ((x, y), (W - 1 - x, y), (x, H - 1 - y), (W - 1 - x, H - 1 - y)):
                    m[yy, xx] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tz", default=os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata"))
    ap.add_argument("--lat", type=float, default=float(os.environ.get("LANDSCAPE_LAT", 28.61)))
    ap.add_argument("--lon", type=float, default=float(os.environ.get("LANDSCAPE_LON", 77.21)))
    ap.add_argument("--label", default=os.environ.get("LANDSCAPE_LABEL"))
    ap.add_argument("--time", help="local time to render, e.g. 2026-12-17T18:05 (default: now)")
    ap.add_argument("--out", default="landscape.gif")
    ap.add_argument("--preview", help="also save one frame as PNG here")
    ap.add_argument("--frames-out", help="also save clock-free frames (.npz) for the live clock")
    a = ap.parse_args()

    tz = ZoneInfo(a.tz)
    now = datetime.fromisoformat(a.time).replace(tzinfo=tz) if a.time else datetime.now(tz)
    label = (a.label or now.tzname() or a.tz).upper()

    scene = Scene(now, a.lat, a.lon, label)
    scene.build()
    frames = [np.clip(scene.render(t), 0, 255).astype(np.uint8) for t in range(F)]

    scrim = scrim_layer()
    text = text_layer(now, label, scene.phase())
    clean, big = [], []
    for fr in frames:
        im = Image.fromarray(fr).resize((W * SCALE, H * SCALE), Image.NEAREST).convert("RGBA")
        im.alpha_composite(scrim)
        clean.append(im.convert("RGB"))
        im.alpha_composite(text)
        big.append(im.convert("RGB"))
    # Palette sample: a few whole frames (weighted by area) plus every distinct colour of the
    # animation once each, so small warm details (lit windows, lanterns, logs) keep their own
    # colours instead of losing them to the large sky and lake.
    sample = [np.array(im).reshape(-1, 3) for im in big[:: F // 6][:6]]
    uniq = np.unique((np.concatenate([f.reshape(-1, 3) for f in frames]) >> 2), axis=0) << 2
    sample.append(np.repeat(uniq, max(1, sum(len(x) for x in sample) // (3 * len(uniq))), axis=0))
    sample = np.concatenate(sample)
    side = int(math.ceil(math.sqrt(len(sample))))
    sample = np.concatenate([sample, np.repeat(sample[:1], side * side - len(sample), axis=0)])
    strip = Image.fromarray(sample.reshape(side, side, 3).astype(np.uint8))
    pal_img = strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(pal_img.getpalette()[: 255 * 3], dtype=np.uint8).reshape(255, 3)
    mask = np.kron(corner_mask(), np.ones((SCALE, SCALE), dtype=bool))

    def to_idx(ims):
        arr = np.stack([np.array(im.quantize(palette=pal_img, dither=Image.Dither.NONE)) for im in ims])
        arr[:, mask] = 255
        return arr

    encode_gif(to_idx(big), pal, a.out)
    if a.frames_out:   # clock-free frames for the live clock service (api/landscape.py)
        np.savez_compressed(a.frames_out, idx=to_idx(clean), pal=pal,
                            rendered=np.array(now.isoformat()))
    if a.preview:
        big[F // 3].save(a.preview)
    print(f"{a.out}: {now:%Y-%m-%d %H:%M} {label} sun {scene.alt:+.1f}° "
          f"moon {scene.moon_alt:+.1f}° ({scene.illum:.0%} lit) -> {scene.phase()}")


if __name__ == "__main__":
    main()
