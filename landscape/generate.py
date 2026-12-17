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
# one pinhole camera shared by the terrain, the meadow and the water
HY = 118.0               # true horizon on screen
CAM_H = 10.0             # camera height above the lake
FOC = 200.0              # focal length in art pixels
Z0 = CAM_H * FOC / (HOR - HY)   # distance to the far shore
PEAK_X = 100.0           # world x of the main peak
MT_SCALE = 1.0           # overall mountain height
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


def vhash(a, b, seed=0):
    """Vectorised integer hash -> [0, 1)."""
    a = np.asarray(a).astype(np.int64)
    b = np.asarray(b).astype(np.int64)
    h = (a * 374761393 + b * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFF) / 65536.0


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
    TREE_BASE = (84, 142)
    LEFT = [(0, 139), (30, 137), (62, 136), (92, 137), (114, 141), (132, 147), (148, 157), (160, 170),
            (168, 186), (172, 200)]
    RIGHT = [(262, 200), (268, 186), (278, 173), (288, 165), (300, 157), (312, 153), (340, 152),
             (370, 150), (400, 149)]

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
        self._build_water_details()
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
        self.sky_glow = img.copy()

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

    # ================================================================ terrain (height-field ray march)
    def _ridged2(self, x, y, oct_=7):
        """Ridged multifractal: each octave is weighted by the one before, so detail
        gathers along ridgelines the way erosion leaves it."""
        nz = self.nz_fixed
        s, norm = 0.0, 0.0
        amp, f, w = 0.5, 1.0, 1.0
        for o in range(oct_):
            r = 1 - np.abs(2 * nz(x * f + o * 17.3, y * f + o * 9.1) - 1)
            r = r * r * w
            w = np.clip(r * 1.8, 0, 1)
            s = s + r * amp
            norm += amp
            amp *= 0.52
            f *= 2.02
        return s / norm

    def terrain_h(self, wx, z):
        nz = self.nz_fixed
        u, v = wx / 620.0, z / 620.0
        wu = nz(u * 0.6 + 31.7, v * 0.6 + 3.1) - 0.5
        wv = nz(u * 0.6 + 7.3, v * 0.6 + 41.9) - 0.5
        r = self._ridged2(u + 0.8 * wu + 50, v + 0.8 * wv + 20)
        far = smooth(Z0 + 120, 1300.0, z)
        peak = np.exp(-((wx - PEAK_X) / 520.0) ** 2 - ((z - 1600.0) / 600.0) ** 2)
        mass = 0.4 + 0.6 * nz.fbm(u * 0.35 + 70, v * 0.35 + 11, 3)
        hills = 5 + 14 * nz.fbm(wx / 90.0 + 200, z / 90.0, 4) * smooth(Z0 - 10, Z0 + 200, z)
        return hills + far * (MT_SCALE * (420 * mass * r ** 1.15 + 520 * peak * (0.6 + 0.4 * r)))

    def _build_mountains(self):
        nz = self.nz_fixed
        rows = np.arange(HOR, dtype=float)[:, None]
        cols = np.arange(W, dtype=float)
        ybuf = np.full(W, float(HOR))
        hz = np.zeros((HOR, W))
        hh = np.zeros((HOR, W))
        z = Z0
        while z < 7000:
            wx = (cols - W / 2) * z / FOC
            h = self.terrain_h(wx, np.full(W, z))
            y = HY - (h - CAM_H) * FOC / z
            m = (rows >= y[None]) & (rows < ybuf[None])
            if m.any():
                hz[m] = z
                hh[m] = np.broadcast_to(h[None], m.shape)[m]
            ybuf = np.minimum(ybuf, y)
            z *= 1.006
        self.ridge_y = ybuf
        P = hz > 0
        py, px = np.nonzero(P)
        pz, ph = hz[P], hh[P]
        pwx = (px - W / 2) * pz / FOC
        e = np.maximum(2.0, pz * 0.005)
        dx = (self.terrain_h(pwx + e, pz) - ph) / e
        dz = (self.terrain_h(pwx, pz + e) - ph) / e
        nl = np.sqrt(dx * dx + 1 + dz * dz)
        Nx, Ny, Nz = -dx / nl, 1 / nl, -dz / nl

        src_alt = self.alt if self.alt > -3 else self.moon_alt
        elev = clamp(src_alt / 45, 0.06, 1.0)
        L = np.array([self.lx * 0.85, 0.3 + 0.7 * elev, -0.55])
        L /= np.linalg.norm(L)
        diff = np.clip(Nx * L[0] + Ny * L[1] + Nz * L[2], 0, 1)

        slope = 1 - Ny
        zb = nz.fbm(pwx / 40.0 + 9, pz / 40.0, 3)
        near = np.exp(-(pz - Z0) / 450.0)            # how much fine detail survives distance
        tree_line = 120 + 120 * (zb - 0.5) * 2 + 40 * (1 - Ny)
        snow_line = 300 * MT_SCALE + 140 * (zb - 0.5) - 160 * (Ny - 0.8) + (BAYER[py, px] - 0.5) * 16
        strata = 0.8 + 0.4 * nz(ph / 7.0 + pwx / 260.0, pwx / 90.0 + 4)
        crack = nz(pwx / 3.0 + 11, ph / 3.0) < 0.28
        alb = np.array((118, 110, 104), dtype=float) * strata[:, None]
        alb[crack] *= 1 - 0.25 * near[crack, None]
        scree = (slope < 0.35) & (ph > tree_line)
        alb[scree] = alb[scree] * 0.6 + np.array((150, 140, 124)) * 0.4
        meadow = (ph < tree_line + 40) & (ph >= tree_line) & (slope < 0.5)
        alb[meadow] = np.array((92, 104, 68)) * (0.85 + 0.3 * zb[meadow, None])
        forest = (ph < tree_line) & (slope < 0.75)
        crowns = (vhash(px, py, 31) > 0.62) * 0.25 - (vhash(px + 1, py + 1, 32) > 0.7) * 0.3
        canopy = 0.75 + 0.5 * (nz(pwx / 5.0 + 3, pz / 5.0 + 8) - 0.5) * near + crowns * (0.4 + 0.6 * near)
        fgrad = np.clip((ph - 10) / 140, 0, 1)
        fcol = np.array((30, 58, 44)) * (1 - fgrad[:, None]) + np.array((52, 80, 54)) * fgrad[:, None]
        alb[forest] = fcol[forest] * canopy[forest, None]
        snow = (ph > snow_line) & (slope < 0.62)
        alb[snow] = np.array((236, 242, 252)) * (0.93 + 0.07 * zb[snow, None])

        shade = np.floor(diff * 7 + BAYER[py, px]) / 7      # posterised light: pixel-art banding
        sky_amb = (0.55 + 0.45 * Ny)[:, None]
        c = alb * (self.amb * sky_amb + self.dcol * self.direct * shade[:, None] * 1.2)
        c[snow] += np.array((10, 16, 34)) * self.amb      # snow picks up sky blue in shade
        haze = (1 - np.exp(-(pz - Z0) / 1600.0)) * 0.86
        haze = np.floor(haze * 12 + BAYER[py, px] * 0.999) / 12
        c = c + (self.sky_glow[py, px] - c) * haze[:, None]

        col = np.zeros((H, W, 3))
        alpha = np.zeros((H, W), dtype=bool)
        col[py, px] = c
        alpha[py, px] = True

        # a ragged line of pines on the far shore
        hor = np.array(self.sky_hor)
        r = random.Random(5)
        pxs = 0.0
        while pxs < W:
            hgt = r.randint(4, 11)
            bx = int(pxs)
            by = HOR - 1 - r.randint(0, 2)
            for j in range(hgt):
                yy = by - hgt + j
                hw = int((j / hgt) * hgt * 0.32 + (1 if j % 3 == 2 else 0))
                for ddx in range(-hw, hw + 1):
                    xx = bx + ddx
                    if 0 <= xx < W and 0 <= yy < HOR:
                        side = ddx * self.lx
                        n = 0.7 if side > 0 and abs(ddx) >= hw - 1 else -0.3 if side < 0 else 0.0
                        cc = self.light((28 + 10 * (j % 3 == 0), 58, 44), n)
                        col[yy, xx] = cc + (hor - cc) * 0.12
                        alpha[yy, xx] = True
            pxs += r.uniform(1.5, 4.0)
        col[HOR - 1, :] = self.light((22, 36, 34)) * 0.9 + hor * 0.1
        alpha[HOR - 1, :] = True
        self.mcol, self.malpha = col, alpha

    # ================================================================ foreground land
    def _build_ground(self):
        nz = self.nz_fixed
        col = np.zeros((H, W, 3))
        alpha = np.zeros((H, W), dtype=bool)
        land = np.zeros((H, W), dtype=bool)
        topd = np.zeros((H, W))
        edge_n = np.zeros((H, W))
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
                land[top:, x] = True
                topd[top:, x] = np.arange(H - top)
                ya = self.curve(pts, min(W - 1, x + 1))
                yb = self.curve(pts, max(0, x - 1))
                slope = (ya if ya is not None else top) - (yb if yb is not None else top)
                edge_n[top:, x] = slope
        ys, xs = np.nonzero(land)
        z = CAM_H * FOC / (ys - HY)
        gx = (xs - W / 2) * z / FOC
        p = (ys - HY) / (H - HY)
        d = topd[ys, xs]

        # grass colour: large patches, clumps, then pixel blades that lengthen toward the camera
        patch = nz.fbm(gx * 0.06 + 300, z * 0.06, 3)
        clump = nz.fbm(gx * 0.5 + 500, z * 0.5, 3)
        stops = [0.30, 0.42, 0.54, 0.66]
        greens = [(34, 72, 48), (50, 100, 58), (92, 140, 70), (138, 146, 80)]
        alb = np.stack([np.interp(patch, stops, [g[i] for g in greens]) for i in range(3)], axis=1)
        alb *= (0.78 + 0.44 * clump)[:, None]
        Lb = np.maximum(2, (1.5 + 4 * p)).astype(int)
        off = (vhash(xs, 0, 5) * 9).astype(int)
        cell = (ys + off) // Lb
        rb = vhash(xs, cell, 6)
        tip = ((ys + off) % Lb) == 0
        alb[rb > 0.83] *= 1.2
        alb[(rb > 0.83) & tip] *= 1.12
        alb[rb < 0.12] *= 0.74

        # petals fallen under the tree, and its shade by day
        tbx, tby = self.TREE_BASE
        tz = CAM_H * FOC / (tby - HY)
        tgx = (tbx - W / 2) * tz / FOC
        dd = np.hypot((gx - tgx) / 30.0, (z - tz) / 26.0)
        dens = 0.5 * np.exp(-dd * dd * 1.2)
        pet = vhash(xs, ys, 9) < dens * 0.55
        pink = np.where((vhash(xs, ys, 10) > 0.5)[:, None], np.array(PINK[3], float), np.array(PINK[4], float))
        alb[pet] = pink[pet]
        flower = (vhash(xs, ys, 11) < 0.012) & ~pet & (d > 1)
        fcol = np.array([(250, 246, 230), (255, 222, 110), (236, 150, 190)], dtype=float)
        alb[flower] = fcol[(vhash(xs, ys, 12)[flower] * 3).astype(int)]

        # light: gentle undulation + the bank's lip catching light
        u0 = nz.fbm(gx * 0.05 + 700, z * 0.05, 3)
        du_dx = (nz.fbm((gx + 1) * 0.05 + 700, z * 0.05, 3) - u0)
        du_dz = (nz.fbm(gx * 0.05 + 700, (z + 1) * 0.05, 3) - u0)
        n = np.clip(-du_dx * 18 * self.lx + du_dz * 10 + 0.1, -1, 1)
        n += np.clip(edge_n[ys, xs] * 0.25 * self.lx, -0.6, 0.6) * np.exp(-d / 5)
        n[d == 0] += 0.5
        n[d == 1] += 0.25
        c = self.light(alb, np.clip(n, -1, 1))
        ao = 0.55 + 0.45 * np.clip(np.hypot((gx - tgx) / 6.0, (z - tz) / 5.0), 0, 1)
        sh = np.exp(-((gx - tgx - 6) / 40.0) ** 2 - ((z - tz + 4) / 16.0) ** 2) * 0.35 * self.direct
        c *= (ao * (1 - sh))[:, None]
        c *= (1 - 0.22 * p ** 2)[:, None]             # foreground falls into shadow: depth
        col[ys, xs] = c
        alpha[ys, xs] = True

        # boulders at the water's edge, half in the lake
        r = random.Random(4)
        for (bx, by, br) in ((116, 142, 4.5), (124, 145, 3.0), (145, 156, 5.0), (153, 162, 2.6),
                             (163, 177, 3.6), (287, 165, 4.2), (279, 171, 3.0), (272, 181, 4.4)):
            for yy in range(int(by - br), int(by + 2)):
                for xx in range(int(bx - br * 1.4) - 1, int(bx + br * 1.4) + 2):
                    ex, ey = (xx - bx) / (br * 1.35), (yy - by) / br
                    rr = ex * ex + ey * ey + (r.random() - 0.5) * 0.12
                    if rr > 1 or not (0 <= xx < W and 0 <= yy < H):
                        continue
                    nn = clamp((ex * self.lx - ey) * 0.8 + 0.1, -1, 1)
                    base = np.array(STONE[2] if nn > 0.35 else STONE[1] if nn > -0.2 else STONE[0], float)
                    if ey < -0.45 and hsh(xx, yy, 41) > 0.35:
                        base = np.array((70, 96, 58), float)          # moss on the crown
                    if yy >= by:
                        base *= 0.7                                    # wet foot
                    col[yy, xx] = self.light(base, nn)
                    alpha[yy, xx] = True
        self.gcol, self.galpha = col, alpha
        self.land = land

        # reeds along both banks
        self.reeds = []
        for (x0, x1, side) in ((128, 172, "L"), (262, 292, "R")):
            for x in range(x0, x1):
                top = self.ground_top.get((side, x))
                if top is None or hsh(x, 51) > 0.42:
                    continue
                self.reeds.append((x, top, 5 + int(hsh(x, 52) * 9), hsh(x, 53) * TAU, hsh(x, 54) > 0.6))
        self.flowers = []

    # ================================================================ cottage, dock, lanterns
    def _build_cabin(self):
        col, alpha = self.gcol, self.galpha
        lx = self.lx

        def poly(pts):
            im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(im).polygon(pts, fill=1)
            return np.array(im, dtype=bool)

        def line(p0, p1, width=1):
            im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(im).line([p0, p1], fill=1, width=width)
            return np.array(im, dtype=bool)

        def paint(mask, base, n=0.0):
            ys, xs = np.nonzero(mask)
            if not len(ys):
                return
            b = np.asarray(base, dtype=float)
            b = b[ys, xs] if b.ndim == 3 else np.broadcast_to(b, (len(ys), 3))
            nn = np.asarray(n, dtype=float)
            nn = nn[ys, xs] if nn.ndim == 2 else np.full(len(ys), float(nn))
            col[ys, xs] = self.light(b, nn)
            alpha[ys, xs] = True

        WOOD = np.array([(70, 46, 34), (104, 70, 48), (132, 92, 62), (158, 116, 80)], dtype=float)
        RF = np.array([(84, 38, 40), (124, 52, 48), (156, 70, 58), (186, 96, 74)], dtype=float)
        n_front = -lx * 0.55 + 0.05
        n_side = lx * 0.55 - 0.12
        X, Y = XX, YY

        # foundation stones, down to wherever the ground is
        found = np.zeros((H, W), dtype=bool)
        for x in range(304, 366):
            top = self.ground_top.get(("R", x), 152)
            yb = 151 if x <= 331 else 151 - (x - 331) * 3 / 33
            found[int(yb) - 2:top + 1, x] = True
        stone = np.where(((X + (Y // 2) * 3) % 5 == 0) | (Y % 2 == 0), 0.8, 1.0)
        paint(found, np.array(STONE[1])[None, None] * stone[..., None], np.where(X <= 331, n_front, n_side))

        # side wall (logs) receding to the right
        side = poly([(331, 135.5), (364, 132.5), (364, 148), (331, 151)])
        top_s = 135.5 - (X - 331) * 3 / 33
        bot_s = 151 - (X - 331) * 3 / 33
        v = np.clip((Y - top_s) / np.maximum(1, bot_s - top_s), 0, 0.999)
        k = (v * 8).astype(int)
        seam = ((v * 8) % 1) < 0.2
        wood = WOOD[2][None, None] * (0.9 + 0.2 * vhash(X // 6, k, 3))[..., None]
        wood = np.where(seam[..., None], WOOD[0], wood)
        eave_sh = np.where(v < 0.16, -0.5, 0.0)
        paint(side, wood, n_side + eave_sh)
        ends = np.zeros((H, W), dtype=bool)
        for i in range(8):                                   # round log ends at the corner
            yc = 135.5 + (i + 0.5) * (151 - 135.5) / 8
            ends |= (np.abs(X - 331.5) <= 1) & (np.abs(Y - yc) <= 0.6)
        paint(ends & side, WOOD[3], n_front)

        # front gable wall (vertical planks)
        front = poly([(306, 135), (331, 135), (331, 151), (306, 151)]) | poly([(306, 135), (331, 135), (318.5, 122)])
        plank = (X - 306) // 3
        pk = vhash(plank, 0, 7)
        fw = WOOD[2][None, None] * (0.88 + 0.22 * pk)[..., None]
        fw = np.where(((X - 306) % 3 == 0)[..., None], WOOD[1], fw)
        paint(front, fw, n_front)
        under = line((318.5, 123), (305, 137), 2) & front   # shadow under the left barge board
        paint(under, WOOD[0], -0.6)

        # roof: side plane with shingle rows, then barge boards and ridge
        roof = poly([(318.5, 120), (351, 117), (368, 131.5), (335.5, 134.5)])
        s = np.clip(((X - 318.5) * 14.5 + (Y - 120) * 17) / (17 ** 2 + 14.5 ** 2), 0, 0.999)
        rowi = (s * 7).astype(int)
        tab = vhash((X + rowi * 2) // 3, rowi, 9)
        rf = RF[2][None, None] * (0.86 + 0.24 * tab)[..., None]
        rf = np.where((((s * 7) % 1) > 0.78)[..., None], RF[0], rf)
        moss = (self.nz_fixed(X * 0.4 + 7, Y * 0.4) > 0.74) & (rowi >= 4)
        rf = np.where(moss[..., None], np.array((86, 104, 62)), rf)
        paint(roof, rf, 0.3 + 0.35 * lx)
        paint(line((318.5, 120), (351, 117), 1), RF[3], 0.6)
        paint(line((318.5, 120), (301, 137.5), 2), RF[1], n_front + 0.2)
        paint(line((318.5, 120), (336, 135), 2), RF[1], n_front + 0.2)
        paint(line((302, 138), (306, 138), 1), RF[0], 0)

        # chimney
        ch = poly([(352, 106), (358, 106), (358, 123), (352, 124)])
        chs = np.where(((X + (Y // 2) * 2) % 4 == 0) | (Y % 2 == 0), 0.82, 1.0)
        paint(ch, np.array(STONE[2])[None, None] * chs[..., None], lx * 0.5)
        paint(poly([(351, 105), (359, 105), (359, 106), (351, 106)]), STONE[0], 0.4)
        self.chimney = (355, 104)

        # door, porch lamp, windows with frames and flower boxes
        door = poly([(314, 140), (322, 140), (322, 151), (314, 151)])
        paint(door, WOOD[1], n_front - 0.3)
        paint(door & ((X == 314) | (X == 322) | (Y == 140)), WOOD[0], 0)
        paint(door & (X == 318) & (Y > 141), WOOD[0], 0)
        paint((X == 320) & (Y == 146), (220, 186, 96), 0.6)
        paint((X == 325) & (Y >= 139) & (Y <= 140), (40, 34, 34), 0)
        self.door_lamp = (325, 141)
        self.windows = []
        for (wx, wy) in ((338, 138), (352, 137), (316, 126)):
            ww, wh = (6, 6) if wy > 130 else (5, 4)
            frame = (X >= wx - 1) & (X <= wx + ww) & (Y >= wy - 1) & (Y <= wy + wh)
            paint(frame, WOOD[0], 0)
            if wy > 130:
                paint((X >= wx - 2) & (X <= wx + ww + 1) & (Y == wy + wh + 1), WOOD[3], 0.4)
                box = (X >= wx - 1) & (X <= wx + ww) & (Y == wy + wh + 2)
                paint(box, WOOD[1], 0.0)
                fl = ((Y == wy + wh + 2) | (Y == wy + wh + 1)) & (X >= wx) & (X <= wx + ww - 1) & (vhash(X, Y, 13) > 0.55)
                paint(fl, (236, 96, 120), 0.4)
            self.windows.append((wx, wy, ww, wh))

        # woodpile against the side wall
        for i, (cx, cy) in enumerate(((367, 147), (370, 147), (373, 147), (368.5, 145), (371.5, 145), (370, 143))):
            m = np.hypot(X - cx, Y - cy) <= 1.3
            paint(m, WOOD[3] if i % 2 else WOOD[2], 0.3)
            paint((np.abs(X - cx) < 0.5) & (np.abs(Y - cy) < 0.5), WOOD[1], 0)

        # stepping stones from the door to the dock
        for (sx, sy) in ((316, 153), (309, 155), (302, 157)):
            paint(((X - sx) / 2.6) ** 2 + ((Y - sy) / 1.1) ** 2 <= 1, STONE[2], 0.4)

        # dock: planks with gaps, a dark side face, posts
        dy = 158
        for x in range(236, 300):
            if x % 5 == 4:
                paint((X == x) & (Y == dy), WOOD[0], 0)
            else:
                paint((X == x) & (Y == dy), WOOD[3] if (x // 5) % 2 else WOOD[2], 0.5)
            paint((X == x) & (Y == dy + 1), WOOD[0], -0.3)
        self.posts = [238, 252, 266, 280, 294]
        for x in self.posts:
            paint((X == x) & (Y >= dy + 2) & (Y <= dy + 8), (56, 40, 30), 0)
        # lantern post at the dock end
        self.lantern = (240, dy - 11)
        paint((X == 240) & (Y >= dy - 9) & (Y < dy), (60, 44, 32), 0)
        for (ddx, ddy) in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1), (0, -2)):
            paint((X == 240 + ddx) & (Y == dy - 11 + ddy), (40, 36, 36), 0)

    def _build_water_details(self):
        g = self.galpha
        near = np.zeros_like(g)
        near[:-1] |= g[1:]
        near[:, :-1] |= g[:, 1:]
        near[:, 1:] |= g[:, :-1]
        m = ~g & near & (YY >= HOR + 1) & ~((YY <= 162) & (XX >= 233) & (XX <= 301))
        self.shore_foam = np.nonzero(m)
        self.pads = []
        for (px_, py_, fl) in ((178, 188, True), (186, 194, False), (173, 197, False), (192, 184, False),
                               (199, 196, True), (208, 191, False)):
            if not g[py_, px_]:
                self.pads.append((px_, py_, int(2 + 3 * (py_ - HOR) / (H - HOR)), fl))

    # ================================================================ the old cherry tree
    def _build_tree(self):
        r = random.Random(8)
        nz = self.nz_fixed
        self.tree_base = self.TREE_BASE
        segs = []                     # x0, y0, x1, y1, th0, th1

        def seg(x0, y0, x1, y1, t0, t1):
            segs.append((x0, y0, x1, y1, t0, t1))

        def grow(x, y, ang, ln, th, depth):
            a2 = ang + r.uniform(-0.22, 0.22)
            if math.sin(a2) > -0.15:                    # old limbs reach out, never down
                a2 -= 0.25
            x1, y1 = x + math.cos(a2) * ln, y + math.sin(a2) * ln
            seg(x, y, x1, y1, th, max(0.8, th * 0.74))
            if depth == 0:
                tips.append((x1, y1))
                return
            n = 2 if r.random() < 0.6 else 3
            for i in range(n):
                sp = r.uniform(0.35, 0.7)
                a = a2 + (sp if i == 0 else -sp if i == 1 else r.uniform(-0.2, 0.2))
                grow(x1, y1, a, ln * r.uniform(0.68, 0.84), max(0.8, th * 0.7), depth - 1)
            if depth <= 2:
                tips.append((x1, y1))

        tips = []
        bx, by = self.tree_base
        # roots flaring over the ground
        for (ex, ey, t0) in ((58, 144, 5), (68, 146, 4), (104, 146, 4), (112, 143, 5), (92, 147, 3)):
            mx, my = (bx + ex) / 2, (by + ey) / 2 - 1.5
            seg(bx, by - 2, mx, my, t0 + 2, t0)
            seg(mx, my, ex, ey, t0, 1.2)
        # a thick, twisting trunk
        seg(bx, by, bx - 3, by - 12, 15, 13)
        seg(bx - 3, by - 12, bx - 1, by - 24, 13, 11)
        fx, fy = bx - 1, by - 24
        limbs = [((34, 98), 9, 6.0, 4), ((58, 76), 8, 5.0, 4), ((100, 72), 8, 5.0, 4),
                 ((146, 100), 8.5, 5.5, 4), ((84, 62), 7, 4.5, 3), ((16, 112), 6, 4.0, 3),
                 ((170, 112), 6, 4.0, 3)]
        for (ex, ey), t0, t1, dep in limbs:
            sx, sy = fx, fy
            if ex < 30 or ex > 160:               # long low limbs branch off the big ones
                sx, sy = (fx + (34 if ex < 30 else 146)) / 2, (fy + (98 if ex < 30 else 100)) / 2
            mx = (sx + ex) / 2 + r.uniform(-4, 4)
            my = (sy + ey) / 2 - abs(ex - sx) * 0.12
            seg(sx, sy, mx, my, t0, (t0 + t1) / 2)
            seg(mx, my, ex, ey, (t0 + t1) / 2, t1)
            ang = math.atan2(ey - my, ex - mx)
            grow(ex, ey, ang, 9, t1 * 0.8, dep - 1)
            grow(mx, my, ang - 0.7 * (1 if ex > fx else -1), 8, t1 * 0.6, 2)

        # ---- bark pixels: cylinder shading, fissures, moss on top of the big limbs
        Ls = np.array([self.lx, -0.7])
        Ls /= np.linalg.norm(Ls)
        pix = {}
        for si, (x0, y0, x1, y1, t0, t1) in enumerate(segs):
            Lg = math.hypot(x1 - x0, y1 - y0) or 1
            tx, ty = (x1 - x0) / Lg, (y1 - y0) / Lg
            nxv, nyv = -ty, tx
            steps = int(Lg * 2) + 1
            for i in range(steps + 1):
                f = i / steps
                cx, cy = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
                rad = (t0 + (t1 - t0) * f) / 2
                R = int(math.ceil(rad))
                for ddy in range(-R, R + 1):
                    for ddx in range(-R, R + 1):
                        if ddx * ddx + ddy * ddy > rad * rad + 0.3:
                            continue
                        px_, py_ = int(round(cx + ddx)), int(round(cy + ddy))
                        u = (ddx * nxv + ddy * nyv) / max(rad, 0.5)
                        pix[(px_, py_)] = (u, f * Lg, rad, nxv, nyv, si)
        BK = [(46, 36, 34), (70, 54, 48), (98, 76, 64), (128, 102, 84)]
        tx_, ty_, tc_ = [], [], []
        for (px_, py_), (u, along, rad, nxv, nyv, si) in pix.items():
            facing = (nxv * Ls[0] + nyv * Ls[1]) * u
            n = clamp(facing * 0.9 + 0.05 - 0.35 * (1 - math.sqrt(max(0, 1 - u * u))), -1, 1)
            lv = clamp(int((n + 1) * 1.9), 0, 3)
            c = np.array(BK[lv], dtype=float)
            if rad > 1.6:
                fis = nz(along * 0.35 + si * 7.1, u * rad * 1.3 + si * 3.3)
                if fis > 0.64:
                    c = np.array(BK[0], float)
                elif fis < 0.2:
                    c *= 1.1
                up = -(nyv * u)
                if rad > 2.5 and up > 0.35 and nz(along * 0.2 + 40, px_ * 0.2) > 0.55:
                    c = np.array((72, 96, 56), float) * (1.0 + 0.2 * up)
            tx_.append(px_)
            ty_.append(py_)
            tc_.append(self.light(c, n * 0.6))
        for (kx, ky) in ((82, 128), (85, 134), (80, 122)):          # knots
            for ddy in range(-2, 3):
                for ddx in range(-1, 2):
                    if (kx + ddx, ky + ddy) in pix:
                        tx_.append(kx + ddx)
                        ty_.append(ky + ddy)
                        edge = abs(ddy) == 2 or abs(ddx) == 1
                        tc_.append(self.light(BK[2] if edge else BK[0], 0))
        self.trunk_x = np.array(tx_, dtype=float)
        self.trunk_y = np.array(ty_, dtype=float)
        self.trunk_c = np.array(tc_)

        # ---- canopy: a density field of blossom clumps with fluffy, broken edges
        blobs = []
        for (tx0, ty0) in tips:
            blobs.append((tx0 + r.uniform(-2, 2), ty0 + r.uniform(-3, 1), r.uniform(5.5, 8.5)))
        for (x0, y0, x1, y1, t0, t1) in segs:
            if y1 < by - 26 and (t1 <= 4.5 and r.random() < 0.55 or t1 > 4.5):
                blobs.append(((x0 + x1) / 2 + r.uniform(-3, 3), (y0 + y1) / 2 + r.uniform(-4, 1),
                              r.uniform(6, 9)))
        for (ex, ey), *_ in limbs:
            blobs.append((ex + r.uniform(-4, 4), ey - 5, r.uniform(9, 12)))
        for i in range(len(limbs)):
            for j in range(i + 1, len(limbs)):
                (ax, ay), (bx2, by2) = limbs[i][0], limbs[j][0]
                if abs(ax - bx2) < 50 and min(ay, by2) < 100:
                    blobs.append(((ax + bx2) / 2, (ay + by2) / 2 - 4, r.uniform(9, 12)))
        bxs = np.array([b[0] for b in blobs])
        bys = np.array([b[1] for b in blobs])
        brs = np.array([b[2] for b in blobs])
        x0b, x1b = int(max(0, (bxs - brs * 1.6).min())), int(min(W, (bxs + brs * 1.6).max()))
        y0b, y1b = int(max(0, (bys - brs * 1.6).min())), int(min(H, (bys + brs * 1.6).max()))
        gy, gx = np.mgrid[y0b:y1b, x0b:x1b].astype(float)
        dn = np.hypot(gx[..., None] - bxs, (gy[..., None] - bys) * 1.1) / brs     # (h, w, nblobs)
        D = np.exp(-dn ** 2).sum(-1)
        cid = np.argmin(dn, axis=-1)
        brk = (0.42 * (nz.fbm(gx * 0.09 + 5, gy * 0.09 + 9, 3) - 0.5) + 0.34 * (nz(gx * 0.45, gy * 0.45) - 0.5)
               + 0.22 * (vhash(gx, gy, 78) - 0.5))
        can = (D + brk) > 0.42
        hole = (nz(gx * 0.28 + 60, gy * 0.28 + 20) < 0.2) & (D < 1.1)
        can &= ~hole

        ccx, ccy, ccr = bxs[cid], bys[cid], brs[cid]
        ddx, ddy = (gx - ccx) / ccr, (gy - ccy) / ccr
        nzc = np.sqrt(np.clip(1 - ddx ** 2 - ddy ** 2, 0, 1))
        Lc = np.array([self.lx * 0.7, -0.75, 0.55])
        Lc /= np.linalg.norm(Lc)
        lam = ddx * Lc[0] + ddy * Lc[1] + nzc * Lc[2]
        ys_c = gy[can]
        ytop, ybot = ys_c.min(), ys_c.max()
        dome = 0.35 - 0.75 * (gy - ytop) / max(1, ybot - ytop) + 0.2 * self.lx * (gx - bx) / 90
        flo = 0.6 * (nz(gx * 0.9 + 3, gy * 0.9 + 7) - 0.5) + 0.4 * (vhash(gx, gy, 77) - 0.5)
        shade = 0.6 * lam + dome + 0.55 * flo + 0.45 * np.clip(D - 1.3, -0.9, 0.3)   # hollows between clumps
        below = np.roll(can, -2, axis=0)
        shade = np.where(can & ~below, shade - 0.3, shade)                                  # canopy underside
        idx = np.clip((shade + 0.6) * 3.0 + (BAYER[y0b:y1b, x0b:x1b] - 0.5) * 0.9, 0, 5).astype(int)

        cy_, cx_ = np.nonzero(can)
        ci = cid[cy_, cx_]
        order = np.argsort(bys[ci], kind="stable")
        cy_, cx_, ci = cy_[order], cx_[order], ci[order]
        X_ = cx_ + x0b
        Y_ = cy_ + y0b
        pal = np.array([self.bloom(c, 0.0) for c in PINK])
        self.cl_cx, self.cl_cy = bxs, bys
        rr = random.Random(3)
        self.cl_ph = np.array([rr.random() * TAU for _ in blobs])
        self.bl_cid = ci
        self.bl_ox = X_ - bxs[ci]
        self.bl_oy = Y_ - bys[ci]
        self.bl_c = pal[idx[cy_, cx_]]
        self.bl_shadow = self.bloom(PINK[0], -0.6) * 0.75
        self.clusters = blobs
        self.canopy_bottom = {}
        for x, y in zip(X_, Y_):
            if y > self.canopy_bottom.get(x, -1):
                self.canopy_bottom[x] = y
        self.tree_h = by - ytop
        self._build_lanterns()

    def _build_lanterns(self):
        bx = self.tree_base[0]
        cand = sorted(((y, x) for x, y in self.canopy_bottom.items()
                       if abs(x - bx) > 12 and 10 < x < 175), reverse=True)
        picks = []
        for y, x in cand:
            if all(abs(x - px) >= 22 for px, _ in picks):
                picks.append((x, y))
            if len(picks) == 5:
                break
        self.lanterns = [(int(x), int(y) - 7, int(y) + 1 + (i % 2) * 3, i) for i, (x, y) in enumerate(picks)]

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
            if side == "R" and 300 <= x <= 376:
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
        self._reeds(img, t)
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
        nz = self.nz_fixed
        ys, xs = YY[HOR:], XX[HOR:]
        p = (ys - HOR) / (H - HOR)                  # 0 at the far shore, 1 at the camera
        v = 60.0 / (ys - HY)                        # proportional to distance on the water
        o1 = loop_off(t, 1.0, 1, 0.0)
        o2 = loop_off(t, 0.7, 2, 1.3)
        o3 = loop_off(t, 0.6, 3, 2.2)
        sxk = 0.05 / (0.25 + p)                     # ripples stretch out as they come closer
        xc = xs - W / 2                             # centred: ripples converge on the vanishing point
        w1 = nz(xc * sxk + o1[0], v * 3.0 + o1[1])
        w2 = nz(xc * sxk * 2.6 + 40 + o2[0], v * 7.0 + o2[1])
        w3 = nz(xc * sxk * 6.0 + 80 + o3[0], v * 16.0 + o3[1])
        wave = 0.55 * w1 + 0.3 * w2 + 0.15 * w3
        dx = (w2 - 0.5) * (1.0 + 5.0 * p) + (w1 - 0.5) * 2.0
        dy = (w1 - 0.5) * (0.6 + 2.6 * p)

        # mirror the world above the far shoreline, softened by a short vertical smear
        refl = np.zeros_like(ys)[..., None] * 0
        for k, wgt in ((0, 0.5), (1, 0.3), (2, 0.2)):
            syi = np.clip(np.round(2 * HOR - 1 - ys + dy - k * (0.5 + p)), 0, HOR - 1).astype(int)
            sxi = np.clip(np.round(xs + dx), 0, W - 1).astype(int)
            refl = refl + img[syi, sxi] * wgt
        deep = np.array(mix(self.sky_top, (8, 34, 48), 0.6)) * self.amb
        R = (0.9 - 0.55 * p ** 1.2)[..., None]       # Fresnel: far water mirrors, near water shows depth
        lake = refl * R + deep * (1 - R)

        # sky glints on ripple crests, dark troughs between them
        crest = (wave > 0.64 - 0.05 * p) & ((ys.astype(int) % 2 == 0) | (p > 0.5))
        lake = np.where(crest[..., None], vmix(lake, np.array(self.sky_hor) * 1.08, 0.3 + 0.15 * p), lake)
        lake = np.where((wave < 0.33)[..., None], lake * 0.84, lake)

        # sun / moon path: a soft column plus glittering sparks
        bodies = []
        if self.alt > -1:
            bodies.append((self.sun_xy[0], self.sun_disc, 0.95))
        if self.moon_alt > 0 and self.night > 0.2:
            bodies.append((self.moon_xy[0], (240, 238, 222), 0.8 * (0.45 + 0.55 * self.illum)))
        o4 = loop_off(t, 1.5, 2, 0.7)
        for bx, bc, strength in bodies:
            width = 2.5 + 26 * p
            dist = np.abs(xs - bx)
            lake = vmix(lake, bc, np.exp(-(dist / width) ** 2) * 0.16 * strength)
            g = nz(xs * 0.55 + 90 + o4[0], v * 14 + o4[1])
            m = (dist < width) & (g > 0.56 + 0.34 * dist / width)
            lake = np.where(m[..., None], vmix(lake, bc, strength), lake)
        img[HOR:] = lake

        # light along the shore where water laps the banks and boulders
        fm = self.shore_foam
        if fm is not None:
            fy, fx = fm
            a = 0.25 + 0.35 * (nz(fx * 0.4 + o1[0] * 3, fy * 0.4 + o1[1] * 3) > 0.5)
            blend(img, fy, fx, mix(self.sky_hor, (255, 255, 255), 0.35), a * clamp(self.amb.mean() * 1.4))

        # lily pads near the left bank
        for (px_, py_, pw, flower) in self.pads:
            bob = 0.4 * math.sin(TAU * t / F + px_)
            for yy in range(-1, 2):
                for xx in range(-pw, pw + 1):
                    if (xx / (pw + 0.5)) ** 2 + (yy / 1.5) ** 2 > 1:
                        continue
                    if xx == pw // 2 and yy <= 0:
                        continue                                    # the notch
                    c = (64, 118, 64) if yy < 0 else (40, 86, 50)
                    blend(img, [py_ + yy + bob], [px_ + xx], self.light(c, 0.3 if yy < 0 else -0.2), 1.0)
            if flower:
                for (fx_, fy_, fc) in ((0, -2, PINK[4]), (-1, -1, PINK[3]), (1, -1, PINK[3]), (0, -1, (255, 230, 140))):
                    blend(img, [py_ + fy_ + bob], [px_ + fx_], self.bloom(fc, 0.3), 1.0)

        # dock: shadow on the water, wobbling post reflections
        for x in range(236, 300):
            blend(img, [160, 161], [x, x], (14, 18, 26), 0.45)
        for x in self.posts:
            for k in range(14):
                y = 167 + k
                wob = int(round((nz(k * 0.5 + o1[0], x * 0.1 + o1[1]) - 0.5) * 3))
                blend(img, [y], [x + wob], (40, 30, 24), 0.55 * (1 - k / 14))
        if self.dark > 0.2:     # the lantern's warm streak
            lxp, lyp = self.lantern
            for y in range(161, H):
                w = 1 + (y - 161) * 0.2
                for x in range(int(lxp - w), int(lxp + w) + 1):
                    if hsh(x, y, t // 2) > 0.45 + 0.45 * abs(x - lxp) / w:
                        blend(img, [y], [x], LAMP, 0.75 * self.dark)
        if self.alt > 2:  # a fish jumps
            fx, fy = 206, 172
            if 16 <= t < 28:
                q = (t - 16) / 12
                x, y = fx + q * 10, fy - 13 * math.sin(math.pi * q)
                ang = math.cos(math.pi * q)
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

    def _reeds(self, img, t):
        ph = TAU * t / F
        for (x, top, h, p0, head) in self.reeds:
            sway = 1.3 * math.sin(2 * ph + x * 0.09 + p0 * 0.3) + 0.5 * math.sin(3 * ph + p0)
            for j in range(h):
                f = (j + 1) / h
                xx = x + sway * f ** 1.6
                c = mix((40, 70, 40), (110, 140, 70), f)
                blend(img, [top - 1 - j], [xx], self.light(c, 0.3 * self.lx), 1.0)
            if head:
                xx = x + sway
                blend(img, [top - h - 1, top - h, top - h + 1], [xx, xx, xx], self.light((96, 62, 40), 0.2), 1.0)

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
            glows = [(wx + ww // 2, wy + wh // 2, 14, 0.3) for (wx, wy, ww, wh) in self.windows]
            glows += [(self.door_lamp[0], self.door_lamp[1], 11, 0.45), (self.lantern[0], self.lantern[1], 13, 0.45)]
            for (gx, gy, rad, s) in glows:
                sl = (slice(gy - rad, gy + rad), slice(gx - rad, gx + rad))
                dd = np.hypot(XX[sl] - gx, (YY[sl] - gy) * 1.2)
                a = np.clip(1 - dd / rad, 0, 1) ** 1.6 * s * self.dark * flick
                a = np.floor(a * 8 + BAYER[sl]) / 8
                img[sl] = vmix(img[sl], LAMP, a)
            blend(img, [self.lantern[1]], [self.lantern[0]], (255, 236, 170), 1.0)
            blend(img, [self.door_lamp[1]], [self.door_lamp[0]], (255, 236, 170), 1.0)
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
        bx0 = self.cl_cx[self.bl_cid] + self.bl_ox
        by0 = self.cl_cy[self.bl_cid] + self.bl_oy
        oy = np.round(by0).astype(int)
        # whole rows sway together underneath, so the rustling clumps on top never open seams
        ox = np.round(bx0 + self.sway(by0, t)).astype(int)
        m = (ox >= 0) & (ox < W) & (oy >= 0) & (oy < H)
        img[oy[m], ox[m]] = self.bl_c[m]
        jit = 0.7 * np.sin(2 * ph + self.cl_ph)[self.bl_cid]
        ox = np.round(bx0 + self.sway(by0, t) + jit).astype(int)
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


def text_layer(dt, label):
    """Crisp anti-aliased clock with a soft shadow, drawn at full resolution (Inter, OFL)."""
    ow, oh = W * SCALE, H * SCALE
    hm = dt.strftime("%I:%M").lstrip("0")
    ampm = dt.strftime("%p")
    line2 = dt.strftime("%A, %-d %B")
    f_time, f_ampm = _font("Inter-Bold.ttf", 60), _font("Inter-Bold.ttf", 26)
    f_tz, f2 = _font("Inter-SemiBold.ttf", 26), _font("Inter-SemiBold.ttf", 21)
    margin, top = 26, 16
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    w_hm = d0.textlength(hm, font=f_time)
    w_ap = d0.textlength(ampm, font=f_ampm)
    w_tz = d0.textlength(label, font=f_tz)
    right = ow - margin

    def layout(draw, fill):          # "2:28 AM IST" / "Friday, 18 December"
        base = top + 60
        x_tz = right - w_tz
        x_ap = x_tz - 7 - w_ap
        draw.text((x_tz, base), label, font=f_tz, fill=fill, anchor="ls")
        draw.text((x_ap, base), ampm, font=f_ampm, fill=fill, anchor="ls")
        draw.text((x_ap - 8 - w_hm, base), hm, font=f_time, fill=fill, anchor="ls")
        draw.text((right, base + 14), line2, font=f2, fill=fill, anchor="ra")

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
    text = text_layer(now, label)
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
