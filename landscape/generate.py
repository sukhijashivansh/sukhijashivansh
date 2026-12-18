#!/usr/bin/env python3
"""Time-aware pixel-art landscape for a GitHub profile README.

Renders a looping GIF whose sky, light, sun and moon match the real time
(and real sun/moon position) at a location: pure art, no text. The live
image is served by api/landscape.py; .github/workflows/landscape.yml keeps a
fallback copy on the output branch.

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
from PIL import Image, ImageDraw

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
MT_SCALE = 1.35          # overall mountain height
TREE_X = 84              # the cherry tree's column
PATH_X0 = 3.0            # world x where the path meets the viewer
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

    def __init__(self, local_dt, lat, lon):
        self.local = local_dt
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
        self.tree_z, self.cabin_z = 83.0, 95.0
        self._build_sky()
        lo, hi = 40.0, 200.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.ground_y(TREE_X, mid) > self.TREE_BASE[1] + 0.5 else (lo, mid)
        self.tree_z = (lo + hi) / 2
        self._build_land()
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
        """Height of the land: a near meadow, rolling foothills, then the mountains."""
        nz = self.nz_fixed
        u, v = wx / 620.0, z / 620.0
        wu = nz(u * 0.6 + 31.7, v * 0.6 + 3.1) - 0.5
        wv = nz(u * 0.6 + 7.3, v * 0.6 + 41.9) - 0.5
        r = self._ridged2(u + 0.8 * wu + 50, v + 0.8 * wv + 20)
        far = smooth(320.0, 1400.0, z)
        dpk = np.sqrt(((wx - PEAK_X) / 520.0) ** 2 + ((z - 1700.0) / 600.0) ** 2)
        peak = np.exp(-dpk * 1.7) * 0.75 + np.exp(-dpk * dpk) * 0.25      # a pointed summit
        mass = 0.4 + 0.6 * nz.fbm(u * 0.35 + 70, v * 0.35 + 11, 3)
        meadow = 5.0 * (nz.fbm(wx / 45.0 + 400, z / 45.0, 3) - 0.5)
        hills = smooth(110.0, 520.0, z) * (3 + 30 * nz.fbm(wx / 120.0 + 200, z / 120.0, 4))
        mtn = MT_SCALE * (420 * mass * r ** 1.15 + 600 * peak * (0.6 + 0.4 * r))
        return meadow + hills + far * mtn

    def _build_land(self):
        """Ray-march the height field for every column, front to back, then shade it."""
        nz = self.nz_fixed
        top_row = 0
        rows = np.arange(H, dtype=float)[:, None]
        cols = np.arange(W, dtype=float)
        ybuf = np.full(W, float(H))
        hz = np.zeros((H, W))
        hh = np.zeros((H, W))
        z = 18.0
        while z < 7000:
            wx = (cols - W / 2) * z / FOC
            h = self.terrain_h(wx, np.full(W, z))
            y = HY - (h - CAM_H) * FOC / z
            m = (rows >= y[None]) & (rows < ybuf[None])
            if m.any():
                hz[m] = z
                hh[m] = np.broadcast_to(h[None], m.shape)[m]
            ybuf = np.minimum(ybuf, y)
            z *= 1.006 if z > 200 else 1.012
        self.ridge_y = ybuf
        P = hz > 0
        py, px = np.nonzero(P)
        pz, ph = hz[P], hh[P]
        pwx = (px - W / 2) * pz / FOC
        e = np.maximum(0.6, pz * 0.005)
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
        near = np.exp(-(pz - 150) / 450.0).clip(0, 1)
        mtn = pz > 300
        tree_line = 120 + 120 * (zb - 0.5) * 2 + 40 * (1 - Ny)
        snow_line = 300 * MT_SCALE + 140 * (zb - 0.5) - 160 * (Ny - 0.8) + (BAYER[py, px] - 0.5) * 16
        strata = 0.8 + 0.4 * nz(ph / 7.0 + pwx / 260.0, pwx / 90.0 + 4)
        crack = nz(pwx / 3.0 + 11, ph / 3.0) < 0.28
        alb = np.array((112, 104, 100), dtype=float) * strata[:, None]
        alb[crack] *= 0.72
        scree = (slope < 0.35) & (ph > tree_line)
        alb[scree] = alb[scree] * 0.6 + np.array((150, 140, 124)) * 0.4
        meadow_hi = (ph < tree_line + 40) & (ph >= tree_line) & (slope < 0.5)
        alb[meadow_hi] = np.array((92, 104, 68)) * (0.85 + 0.3 * zb[meadow_hi, None])
        forest = (ph < tree_line) & (slope < 0.75) & mtn
        crowns = (vhash(px, py, 31) > 0.62) * 0.25 - (vhash(px + 1, py + 1, 32) > 0.7) * 0.3
        canopy = 0.75 + 0.5 * (nz(pwx / 5.0 + 3, pz / 5.0 + 8) - 0.5) * near + crowns * (0.4 + 0.6 * near)
        fgrad = np.clip((ph - 10) / 140, 0, 1)
        fcol = np.array((30, 58, 44)) * (1 - fgrad[:, None]) + np.array((52, 80, 54)) * fgrad[:, None]
        alb[forest] = fcol[forest] * canopy[forest, None]
        snow = (ph > snow_line) & (slope < 0.62)
        alb[snow] = np.array((238, 243, 252)) * (0.93 + 0.07 * zb[snow, None])

        # ---- the valley: meadow near the camera, fields and copses further back
        val = ~mtn
        vx, vz, vy, vxx = pwx[val], pz[val], py[val], px[val]
        pn = np.clip((vy - HY) / (H - HY), 0, 1)
        patch = nz.fbm(vx * 0.05 + 300, vz * 0.05, 4)           # lush vs thin
        dry = nz.fbm(vx * 0.02 + 610, vz * 0.028 + 40, 4)        # broad sun-dried stretches
        clump = nz.fbm(vx * 0.5 + 500, vz * 0.5, 3)
        stops = [0.28, 0.42, 0.56, 0.72]
        greens = [(32, 54, 38), (54, 80, 48), (86, 106, 58), (118, 126, 70)]
        a = np.stack([np.interp(patch, stops, [g[i] for g in greens]) for i in range(3)], axis=1)
        dm = smooth(0.48, 0.68, dry + 0.1 * (clump - 0.5))[:, None] * 0.7
        straw = np.array((152, 136, 86)) * (0.78 + 0.4 * patch)[:, None]
        a = a * (1 - dm) + straw * dm
        hue = vhash(vxx, vy, 41)                                  # each blade a slightly different hue
        a *= np.stack([0.9 + 0.2 * hue, np.ones_like(hue), 1.1 - 0.2 * hue], axis=1)
        near_v = (vz < 220)
        a *= (0.8 + 0.4 * clump * near_v + 0.2 * ~near_v)[:, None]
        # blades: vertical strokes, bright tips, deep shadow between them (only up close)
        Lb = np.maximum(1, (1.0 + 5 * pn ** 1.5)).astype(int)
        off = (vhash(vxx, 0, 5) * 9).astype(int)
        cell = (vy + off) // Lb
        rb = vhash(vxx, cell, 6)
        tip = ((vy + off) % Lb) == 0
        k = np.clip(pn * 1.6, 0.25, 1.0)
        a[rb > 0.8] *= 1 + 0.18 * k[rb > 0.8, None]
        a[(rb > 0.8) & tip] += np.array((14, 12, 2)) * k[(rb > 0.8) & tip, None]
        a[rb < 0.2] *= 1 - 0.34 * k[rb < 0.2, None]
        thatch = (vhash(vxx, vy, 42) < 0.05 * near_v) & (rb > 0.3)
        a[thatch] = np.array((116, 96, 64)) * (0.85 + 0.3 * vhash(vxx, vy, 43))[thatch, None]
        g = a.mean(axis=1, keepdims=True)                         # tame the saturation, more so far away
        a = g + (a - g) * (0.9 - 0.25 * smooth(150.0, 300.0, vz))[:, None]
        copse = (nz.fbm(vx / 30.0 + 90, vz / 30.0, 3) > 0.56) & (vz > 160)
        cc = np.array((32, 62, 44)) * (0.8 + 0.5 * (vhash(vxx, vy, 33) > 0.6))[:, None]
        a[copse] = cc[copse]
        # a dirt path winding from the cottage toward the viewer
        pcx = self.path_x(vz)
        pw = 1.6 + 0.004 * vz
        onpath = (np.abs(vx - pcx) < pw) & (vz < self.cabin_z + 6)
        pathc = np.array((132, 108, 80)) * (0.85 + 0.3 * vhash(vxx, vy, 34))[:, None]
        pathc[vhash(vxx, vy, 35) > 0.9] = (160, 150, 136)
        a[onpath] = pathc[onpath]
        # petals fallen under the tree, wildflowers in the grass
        tz = self.tree_z
        tgx = (TREE_X - W / 2) * tz / FOC
        dd = np.hypot((vx - tgx) / 24.0, (vz - tz) / 20.0)
        dens = 0.5 * np.exp(-dd * dd * 1.2)
        pet = (vhash(vxx, vy, 9) < dens * 0.6) & ~onpath
        pink = np.where((vhash(vxx, vy, 10) > 0.5)[:, None], np.array(PINK[3], float), np.array(PINK[4], float))
        a[pet] = pink[pet]
        flower = (vhash(vxx, vy, 11) < 0.006 * (vz < 260)) & ~pet & ~onpath & ~copse
        fcl = np.array([(238, 232, 212), (250, 214, 104), (232, 142, 182), (170, 146, 232)], dtype=float)
        a[flower] = fcl[(vhash(vxx, vy, 12)[flower] * 4).astype(int)]
        alb[val] = a

        shade = np.floor(diff * 7 + BAYER[py, px]) / 7      # posterised light: pixel-art banding
        sky_amb = (0.55 + 0.45 * Ny)[:, None]
        c = alb * (self.amb * sky_amb + self.dcol * self.direct * shade[:, None] * 1.1)
        c[snow] += np.array((10, 16, 34)) * self.amb      # snow picks up sky blue in shade
        # contact shade under the tree, and its shadow by day
        cs = np.ones(len(pz))
        tgx_all = (TREE_X - W / 2) * tz / FOC
        cs *= 0.55 + 0.45 * np.clip(np.hypot((pwx - tgx_all) / 6.0, (pz - tz) / 5.0), 0, 1)
        cs *= 1 - np.exp(-((pwx - tgx_all - 5) / 34.0) ** 2 - ((pz - tz + 3) / 12.0) ** 2) * 0.35 * self.direct
        c *= cs[:, None]
        pnear = np.clip((py - HY) / (H - HY), 0, 1)
        c *= (1 - 0.2 * pnear ** 2)[:, None]

        # ridge definition: crests that stand in front of farther land catch a rim of light
        zup = np.zeros((H, W))
        zup[1:] = hz[:-1]
        zz = hz[py, px]
        rim = (zup[py, px] == 0) | (zup[py, px] > zz * 1.25)
        rim &= mtn
        c[rim] = c[rim] * 1.18 + self.dcol * 255 * self.direct * 0.08
        below = np.zeros((H, W))
        below[:-1] = hz[1:]
        cont = (below[py, px] > 0) & (below[py, px] < zz * 0.8) & mtn
        c[cont] *= 0.82

        haze = (1 - np.exp(-np.maximum(pz - 120, 0) / 1600.0)) * 0.86
        haze = np.floor(haze * 12 + BAYER[py, px] * 0.999) / 12
        c = c + (self.sky_glow[py, px] - c) * haze[:, None]

        col = np.zeros((H, W, 3))
        alpha = np.zeros((H, W), dtype=bool)
        col[py, px] = c
        alpha[py, px] = True
        self.mcol, self.malpha = col, alpha
        self.hz = hz
        self.gcol = np.zeros((H, W, 3))
        self.galpha = np.zeros((H, W), dtype=bool)

    def ground_y(self, x, z):
        """Screen row of the land surface at column x and distance z."""
        wx = (x - W / 2) * z / FOC
        h = float(self.terrain_h(np.array([wx]), np.array([z]))[0])
        return HY + (CAM_H - h) * FOC / z

    # ================================================================ cottage, lantern
    DOOR_X = 292.5            # screen x of the door's centre (the path ends here)

    def _build_cabin(self):
        """A plaster-and-timber cottage: front gable toward the viewer, side wall receding right.
        Drawn in design space (ground line at row 151) and shifted onto the terrain."""
        col, alpha = self.gcol, self.galpha
        lx = self.lx
        base = self.ground_y(330, self.cabin_z)
        OY = int(round(151 - base))
        self.cabin_base = base
        house = np.zeros((H, W), dtype=bool)

        def poly(pts):
            im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(im).polygon([(x, y - OY) for x, y in pts], fill=1)
            return np.array(im, dtype=bool)

        def line(p0, p1, width=1):
            im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(im).line([(p0[0], p0[1] - OY), (p1[0], p1[1] - OY)], fill=1, width=width)
            return np.array(im, dtype=bool)

        def paint(mask, base, n=0.0, part=True):
            ys, xs = np.nonzero(mask)
            if not len(ys):
                return
            b = np.asarray(base, dtype=float)
            b = b[ys, xs] if b.ndim == 3 else np.broadcast_to(b, (len(ys), 3))
            nn = np.asarray(n, dtype=float)
            nn = nn[ys, xs] if nn.ndim == 2 else np.full(len(ys), float(nn))
            col[ys, xs] = self.light(b, nn)
            alpha[ys, xs] = True
            if part:
                house[ys, xs] = True

        X, Y = XX, YY + OY

        def rect(x0, y0, x1, y1):
            return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)

        PLASTER = np.array((196, 182, 156), float)     # weathered cream, not white
        TIMBER = np.array((70, 48, 38), float)
        TIMBER_HI = np.array((100, 70, 52), float)
        TRIM = np.array((202, 192, 170), float)
        TILE = np.array([(84, 36, 34), (128, 54, 44), (154, 70, 52), (180, 96, 70)], float)
        SHUTTER = np.array((50, 92, 88), float)
        S0, S1, S2 = (np.array(c, float) for c in STONE)

        B = 151                      # ground line
        FL, FR = 282, 324            # front gable wall
        SL, DD = 56, 4               # side wall length and its perspective drop
        EAVE = B - 26
        AX, AY = (FL + FR) / 2, EAVE - 20

        def drop(x):
            return np.clip(np.asarray(x, float) - FR, 0, SL) * DD / SL

        n_front = -lx * 0.5 + 0.0
        n_side = lx * 0.5 - 0.32
        dX = drop(X)
        grime = 1 - 0.1 * np.clip((Y + np.where(X > FR, dX, 0) - (B - 14)) / 14, 0, 1)
        plaster = PLASTER[None, None] * ((0.95 + 0.08 * self.nz_fixed(X * 0.45 + 40, Y * 0.45)) * grime
                                         * (1 - 0.3 * self.dark))[..., None]     # walls sink into the night

        # ---- walls
        front = rect(FL, EAVE, FR, B) | poly([(FL, EAVE + 0.5), (FR, EAVE + 0.5), (AX, AY)])
        side = poly([(FR, EAVE), (FR + SL, EAVE - DD), (FR + SL, B - DD), (FR, B)])
        paint(front, plaster, n_front)
        paint(side, plaster, n_side)
        paint(front & (line((AX, AY + 1), (FL - 2, EAVE + 2), 4) | line((AX, AY + 1), (FR + 2, EAVE + 2), 4)),
              plaster, n_front - 0.45)
        paint(side & (Y < EAVE - dX + 3.5), plaster, n_side - 0.4)

        # ---- timber frame
        RAIL = B - 9
        tim_f = front & ((X <= FL + 1) | (X >= FR - 1) | ((Y >= EAVE) & (Y < EAVE + 2))
                         | ((Y >= RAIL) & (Y < RAIL + 2)) | ((np.abs(X - AX) < 1) & (Y < EAVE))
                         | ((Y >= AY + 9) & (Y < AY + 11) & (Y < EAVE)))
        brace = (line((FL + 2, EAVE + 2), (FL + 5, EAVE + 5), 1) | line((FR - 2, RAIL), (FR - 7, EAVE + 2), 1)) & front
        paint(tim_f | brace, TIMBER, n_front)
        paint(front & (Y >= EAVE) & (Y < EAVE + 1) & (X > FL + 1) & (X < FR - 1), TIMBER_HI, n_front + 0.2)
        posts = (np.abs(X - (FR + 19)) < 1) | (np.abs(X - (FR + 36)) < 1) | (X >= FR + SL - 1) | (X <= FR + 1)
        tim_s = side & (posts | ((Y >= EAVE - dX) & (Y < EAVE - dX + 2)) | ((Y >= RAIL - dX) & (Y < RAIL - dX + 2)))
        paint(tim_s, TIMBER, n_side)
        # stone plinth: two courses of irregular stones
        yy = Y + np.where(X > FR, dX, 0)
        plinth = (front | side) & (yy >= B - 6)
        crs = ((yy - (B - 6)) // 3).astype(int)
        sx = X + crs * 2 + (vhash(crs, 0, 63) * 3).astype(int)
        sid = (sx // 4).astype(int)
        mortar = ((yy - (B - 6)) % 3 < 0.6) | (sx % 4 < 0.6)
        sv = (0.85 + 0.3 * vhash(sid, crs, 61))
        stone = np.where(mortar, 0.62, sv)
        paint(plinth, S1[None, None] * stone[..., None], np.where(X <= FR, n_front, n_side))

        # ---- door under a little gabled hood
        DX0 = FL + 6
        door = rect(DX0, B - 16, DX0 + 8, B - 1)
        dw = np.where(((X - DX0) % 3 == 0)[..., None], np.array((76, 48, 36)), np.array((106, 68, 48)))
        paint(door, dw, n_front - 0.25)
        paint(door & ((X == DX0) | (X == DX0 + 8) | (Y == B - 16)), TRIM, n_front - 0.05)
        paint(rect(DX0 + 1, B - 13, DX0 + 3, B - 13) | rect(DX0 + 1, B - 5, DX0 + 3, B - 5), (40, 36, 36), 0)
        paint(rect(DX0 + 6, B - 8, DX0 + 6, B - 8), (214, 180, 100), 0.5)
        paint(rect(DX0 - 1, B, DX0 + 9, B), S2, 0.2)
        hood = poly([(DX0 - 3, B - 17), (DX0 + 11, B - 17), (DX0 + 4, B - 23)])
        paint(hood, TILE[2], 0.1 + 0.3 * lx)
        paint(line((DX0 - 3, B - 17), (DX0 + 4, B - 23)) | line((DX0 + 4, B - 23), (DX0 + 11, B - 17)), TILE[0], 0)
        paint(rect(DX0 - 2, B - 16, DX0 + 10, B - 16), TIMBER, n_front - 0.3)
        paint(rect(DX0 - 2, B - 15, DX0 - 2, B - 14) | rect(DX0 + 10, B - 15, DX0 + 10, B - 14), TIMBER, n_front)
        paint(rect(DX0 + 11, B - 15, DX0 + 11, B - 14), (36, 30, 30), 0)
        self.door_lamp = (DX0 + 11, B - 13 - OY)

        # ---- windows (glass is drawn live; frames, sills, shutters and flower boxes here)
        self.windows = []
        wins = [(FL + 22, EAVE + 6, 8, 8, "f"), (int(AX) - 3, AY + 12, 6, 6, "g"),
                (FR + 7, EAVE + 6, 8, 8, "s"), (FR + 24, EAVE + 6, 8, 8, "s"), (FR + 41, EAVE + 6, 8, 8, "s")]
        for (wx, wy, ww, wh, kind) in wins:
            if kind == "s":
                wy = int(round(wy - float(drop(wx + ww / 2))))
            nf = n_side if kind == "s" else n_front
            paint(rect(wx - 1, wy - 1, wx + ww, wy + wh), TRIM, nf)
            paint(rect(wx - 1, wy - 2, wx + ww, wy - 2), TIMBER, nf - 0.2)
            if kind != "g":
                paint(rect(wx - 2, wy + wh + 1, wx + ww + 1, wy + wh + 1), TRIM, nf + 0.2)
                paint(rect(wx - 1, wy + wh + 2, wx + ww, wy + wh + 2), (56, 38, 30), nf - 0.4)
                paint(rect(wx - 1, wy + wh + 4, wx + ww, wy + wh + 4), (96, 64, 46), nf)
                fl = (rect(wx - 1, wy + wh + 2, wx + ww, wy + wh + 3)) & (vhash(X, Y, 13) > 0.4)
                fc = np.where((vhash(X, Y, 14) > 0.5)[..., None], np.array((214, 84, 102)), np.array((228, 198, 104)))
                paint(fl, fc, 0.1)
                paint(rect(wx - 1, wy + wh + 3, wx + ww, wy + wh + 3) & ~fl, (52, 84, 46), nf)
            if kind == "s":
                for sx_ in (wx - 4, wx + ww + 1):
                    sh = rect(sx_, wy - 1, sx_ + 2, wy + wh)
                    paint(sh, SHUTTER, nf)
                    paint(sh & (Y % 2 == 0), SHUTTER * 0.78, nf)
            self.windows.append((wx, wy - OY, ww, wh))

        # ---- roof: tiled side plane, gable overhang, fascia, ridge
        E = (FR + 4, EAVE + 3)
        roof = poly([(AX, AY - 2), (AX + SL, AY - 2 - DD), (E[0] + SL + 1, E[1] - DD), E])
        den = (E[0] - AX) * DD + (E[1] - (AY - 2)) * SL
        u = np.clip(((X - AX) * DD + (Y - (AY - 2)) * SL) / den, 0, 0.999)
        course = (u * 11).astype(int)
        fu = (u * 11) % 1
        along = ((X - AX) * SL - (Y - AY) * DD) / math.hypot(SL, DD)
        tpos = along + course * 2.0
        tile_i = (tpos // 4).astype(int)
        joint = (tpos % 4) < 0.9
        tv = 0.86 + 0.26 * vhash(tile_i, course, 9)
        rc = TILE[2][None, None] * tv[..., None]
        rc = np.where((fu > 0.74)[..., None], TILE[0], rc)
        rc = np.where(((fu < 0.22) & ~joint)[..., None], TILE[3] * (0.9 + 0.1 * tv)[..., None], rc)
        rc = np.where((joint & (fu <= 0.74))[..., None], TILE[1], rc)
        moss = (self.nz_fixed(X * 0.9 + 7, Y * 0.9) > 0.8) & (course >= 6) & (fu > 0.45)
        rc = np.where(moss[..., None], np.array((84, 100, 60)), rc)
        paint(roof, rc, 0.2 + 0.35 * lx)
        # gable overhang: tile edge, fascia boards, ridge cap, eave shadow line
        paint(line((AX, AY - 4), (FL - 5, EAVE + 3), 1), TILE[0], 0)
        paint(line((AX, AY - 3), (FL - 4, EAVE + 3.5), 1) | line((AX, AY - 3), (E[0], E[1] + 0.5), 1), TILE[1], n_front + 0.1)
        fasc = line((AX, AY - 1.5), (FL - 3, EAVE + 3.5), 2) | line((AX, AY - 1.5), (E[0] - 1, E[1] + 0.5), 2)
        paint(fasc & ~roof, (58, 40, 32), n_front)
        paint((line((AX, AY - 0.5), (FL - 2, EAVE + 3.5), 1) | line((AX, AY - 0.5), (E[0] - 2, E[1] + 0.5), 1)) & ~roof,
              TIMBER_HI, n_front + 0.2)
        paint(line((AX, AY - 2), (AX + SL, AY - 2 - DD), 2), TILE[0], -0.1)
        paint(line((AX, AY - 3), (AX + SL, AY - 3 - DD), 1), TILE[3], 0.35)
        paint(line(E, (E[0] + SL + 1, E[1] - DD), 1), (48, 30, 28), -0.2)

        # ---- chimney
        CX = int(AX) + 31
        ch = poly([(CX, 86), (CX + 8, 86), (CX + 8, AY + 4), (CX, AY + 5)])
        crs_c = (Y // 2).astype(int)
        chs = np.where(((X + crs_c * 2) % 4 == 0) | (Y % 2 == 0), 0.78, 1.0) * (0.9 + 0.2 * vhash(X // 2, crs_c, 62))
        paint(ch, S2[None, None] * chs[..., None], np.where(X < CX + 5, n_front + 0.1, n_side + 0.1))
        paint(rect(CX - 1, 84, CX + 9, 85), S0, 0.3)
        paint(rect(CX + 1, 83, CX + 7, 83), (38, 32, 32), 0)
        self.chimney = (CX + 4, 81 - OY)

        # ---- selective outline: the silhouette's own colour, darker
        nb = np.zeros_like(house)
        nb[1:, :] |= ~house[:-1, :]
        nb[:-1, :] |= ~house[1:, :]
        nb[:, 1:] |= ~house[:, :-1]
        nb[:, :-1] |= ~house[:, 1:]
        edge = house & nb
        col[edge] = col[edge] * 0.5 + np.array((22, 14, 18)) * self.amb * 0.5
        corner = (np.abs(X - FR) < 0.6) & (front | side) & (Y > EAVE + 1)
        col[corner] = col[corner] * 0.72

        # ---- bushes and contact shadow
        for (bx, by, br, seed) in ((FL - 2, 149, 4.2, 1), (FR - 2.5, 150, 3.4, 2), (FR + 19, 147.5, 3.0, 3),
                                   (FR + SL - 1, 146.5, 3.6, 4)):
            blob = np.hypot((X - bx) / 1.15, Y - by) <= br + (vhash(X, Y, 70 + seed) - 0.5) * 1.2
            blob &= Y <= by + 1
            shade = np.clip((by - Y) / (2 * br) + 0.35 + 0.15 * (bx - X) * lx / br, 0, 1)
            leaf = np.array((38, 66, 42))[None, None] * (0.7 + 0.6 * shade)[..., None]
            leaf = np.where((vhash(X, Y, 80 + seed) > 0.8)[..., None], leaf * 1.25, leaf)
            paint(blob, leaf, 0.0, part=False)
            bloom = blob & (vhash(X, Y, 90 + seed) > 0.74) & (Y < by - 0.5)
            fc = (190, 140, 214) if seed % 2 else (226, 160, 186)
            paint(bloom, fc, 0.1, part=False)
        for x in range(FL - 6, FR + SL + 6):
            yb = B - float(drop(x)) - OY
            for k, f in ((0, 0.55), (1, 0.7), (2, 0.85)):
                yy_ = int(round(yb)) + k
                if 0 <= yy_ < H and not alpha[yy_, x]:
                    self.mcol[yy_, x] *= f
        self.cabin_x = (FL - 8, FR + SL + 6)

        # a stone lantern beside the path
        lz = 50.0
        pcx = self.path_x(lz)
        lxs = int(round(W / 2 + (pcx - 5) * FOC / lz))
        lb = int(round(self.ground_y(lxs, lz)))
        X, Y = XX, YY
        for (x0_, x1_, y0_, y1_, c_) in ((-3, 3, -1, 0, S0), (-1, 1, -4, -2, S1), (-3, 3, -5, -5, S1),
                                        (-2, 2, -9, -6, S1), (-4, 4, -10, -10, S2), (-2, 2, -11, -11, S2),
                                        (0, 0, -12, -12, S2)):
            paint((X >= lxs + x0_) & (X <= lxs + x1_) & (Y >= lb + y0_) & (Y <= lb + y1_), c_, 0.2 + 0.3 * lx,
                  part=False)
        paint((X >= lxs - 1) & (X <= lxs + 1) & (Y >= lb - 8) & (Y <= lb - 7), (30, 26, 26), 0, part=False)
        self.lantern = (lxs, lb - 8)

    def path_x(self, z):
        """World x of the path's centre line at distance z (zero wiggle at both ends)."""
        t = np.clip((z - 20) / (self.cabin_z - 20), 0, 1)
        door_wx = (self.DOOR_X - W / 2) * self.cabin_z / FOC
        return PATH_X0 + (door_wx - PATH_X0) * t + 6 * np.sin(np.pi * t)

    # ================================================================ the old cherry tree
    def _build_tree(self):
        r = random.Random(8)
        nz = self.nz_fixed
        self.tree_base = self.TREE_BASE
        segs = []                     # x0, y0, x1, y1, th0, th1

        front = set()

        def seg(x0, y0, x1, y1, t0, t1):
            segs.append((x0, y0, x1, y1, t0, t1))
            if 0.9 < t1 < 2.2 and math.hypot(x1 - x0, y1 - y0) > 6 and y1 < self.TREE_BASE[1] - 40 and r.random() < 0.4:
                front.add(len(segs) - 1)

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
        seg(bx + 1, by, bx - 3, by - 12, 18, 15)
        seg(bx - 3, by - 12, bx - 1, by - 24, 15, 12)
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
        for (hx, hy) in ((bx - 2, by - 13),):                        # a hollow worn into the trunk
            for ddy in range(-4, 5):
                for ddx in range(-2, 3):
                    q = (ddx / 2.2) ** 2 + (ddy / 4.2) ** 2
                    if q <= 1 and (hx + ddx, hy + ddy) in pix:
                        tx_.append(hx + ddx)
                        ty_.append(hy + ddy)
                        tc_.append(self.light((20, 14, 14) if q < 0.55 else BK[3], 0.3 if q >= 0.55 else 0))
        for (kx, ky) in ((86, 130), (80, 122), (88, 136)):          # knots
            for ddy in range(-2, 3):
                for ddx in range(-1, 2):
                    if (kx + ddx, ky + ddy) in pix:
                        tx_.append(kx + ddx)
                        ty_.append(ky + ddy)
                        edge = abs(ddy) == 2 or abs(ddx) == 1
                        tc_.append(self.light(BK[2] if edge else BK[0], 0))
        fx_, fy_, fc_ = [], [], []
        for (px_, py_), (u, along, rad, nxv, nyv, si) in pix.items():
            if si in front:
                fx_.append(px_)
                fy_.append(py_)
                fc_.append(self.light(BK[2] if u * self.lx > 0 else BK[1], 0.1))
        self.front_x = np.array(fx_, dtype=float)
        self.front_y = np.array(fy_, dtype=float)
        self.front_c = np.array(fc_).reshape(-1, 3)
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
        dn = np.hypot(gx[..., None] - bxs, (gy[..., None] - bys) * 1.35) / brs    # flattened tiers
        D = np.exp(-dn ** 2).sum(-1)
        cid = np.argmin(dn, axis=-1)
        brk = (0.42 * (nz.fbm(gx * 0.09 + 5, gy * 0.09 + 9, 3) - 0.5) + 0.34 * (nz(gx * 0.45, gy * 0.45) - 0.5)
               + 0.22 * (vhash(gx, gy, 78) - 0.5))
        can = (D + brk) > 0.42
        hole = (nz(gx * 0.28 + 60, gy * 0.28 + 20) < 0.26) & (D < 1.35)
        can &= ~hole
        can |= ((D + brk) > 0.3) & (vhash(gx, gy, 79) > 0.86)        # loose blossoms at the edge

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
        r = random.Random(17)
        bx, by, bh, bph, bc0, bc1 = [], [], [], [], [], []
        tbx, tby = self.tree_base
        for i in range(1400):
            y = int(HY + 12 + (H - HY - 12) * r.random() ** 0.7)
            x = r.uniform(0, W - 1)
            if abs(x - tbx) < 9 and y < tby + 3:
                continue
            if self.cabin_x[0] <= x <= self.cabin_x[1] and y < self.cabin_base + 3:
                continue
            p = (y - HY) / (H - HY)
            base = self.mcol[min(H - 1, y), int(x)]
            bx.append(x)
            by.append(y)
            bh.append(1 + int(p * 6 * (0.5 + r.random())))
            bph.append(r.random() * TAU)
            bc0.append(base * 0.78)
            bc1.append(np.minimum(base * (1.15 + 0.2 * r.random()) + np.array((10, 8, 0)), 255))
        self.blade = (np.array(bx), np.array(by, dtype=float), np.array(bh), np.array(bph),
                      np.array(bc0), np.array(bc1))
        self.flowers = []

    def _build_sprites(self):
        r = random.Random(99)
        self.petals = []
        for i in range(70):
            cx, cy, rad = r.choice(self.clusters)
            y0 = cy + r.uniform(-rad * 0.4, rad * 0.5)
            land = r.uniform(self.tree_base[1] - 4, 194)
            self.petals.append(dict(
                x0=cx + r.uniform(-rad, rad), y0=y0, land=land,
                k=r.choice([1, 1, 2]), off=r.random(), drift=r.uniform(20, 70),
                wob=r.uniform(1.5, 4), wph=r.random(), fall=max(10.0, (land - y0) / 0.82),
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

    def _mist(self, img, t):
        if self.fog <= 0.02:
            return
        y0, y1 = int(HY) - 16, int(HY) + 26
        ys, xs = YY[y0:y1], XX[y0:y1]
        o = loop_off(t, 0.6, 1, 0.3)
        n = self.nz_fixed.fbm(xs * 0.018 + o[0], ys * 0.12 + o[1], 3)
        prof = np.exp(-((ys - HY - 5) / 10) ** 2)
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
                    if mull:
                        img[y, x] = np.array((202, 192, 170)) * self.amb * (0.5 + 0.5 * self.direct)
                    elif lamp:
                        img[y, x] = np.array(LAMP) * (flick * (1.0 - 0.2 * ((y - wy) / wh)))
                    else:   # dark glass with a slanted sky reflection
                        sky = np.array(mix(self.sky_hor, self.sky_top, 0.4))
                        glint = (x - wx) + (y - wy) in (1, 2)
                        img[y, x] = sky * (0.62 if glint else 0.3) + np.array((20, 24, 34)) * self.amb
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
        if len(self.front_x):
            fx = np.round(self.front_x + self.sway(self.front_y, t)).astype(int)
            fy = self.front_y.astype(int)
            m = (fx >= 0) & (fx < W) & (fy >= 0) & (fy < H)
            img[fy[m], fx[m]] = self.front_c[m]

    def _petals(self, img, t):
        gust = 6 * math.sin(TAU * t / F)
        for pt in self.petals:
            p = (pt["k"] * t / F + pt["off"]) % 1.0
            if p < 0.04:
                continue
            x = pt["x0"] + p * pt["drift"] + pt["wob"] * math.sin(TAU * (2 * p + pt["wph"])) + gust * p
            y = pt["y0"] + p * pt["fall"]
            if y >= pt["land"]:              # resting in the grass, then gone
                blend(img, [pt["land"]], [x], pt["col"], min(1.0, 4 * (1 - p)))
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


# ---------------------------------------------------------------- output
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


def render_clean(now, lat, lon):
    """Render the animated scene at art resolution.
    Returns (idx, pal, scene): idx (F, H, W) palette indices (255 = transparent)."""
    scene = Scene(now, lat, lon)
    scene.build()
    frames = [np.clip(scene.render(t), 0, 255).astype(np.uint8) for t in range(F)]
    # Palette sample: whole frames (weighted by area) plus every distinct colour of the animation once.
    sample = [f.reshape(-1, 3) for f in frames[:: F // 6][:6]]
    uniq = np.unique(np.concatenate([f.reshape(-1, 3) for f in frames[:: 3]]) >> 2, axis=0) << 2
    total = sum(len(x) for x in sample)
    sample.append(np.repeat(uniq, max(1, total // (3 * len(uniq))), axis=0))
    sample = np.concatenate(sample).astype(np.uint8)
    side = int(math.ceil(math.sqrt(len(sample))))
    sample = np.concatenate([sample, np.repeat(sample[:1], side * side - len(sample), axis=0)])
    pal_img = Image.fromarray(sample.reshape(side, side, 3)).quantize(
        colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(pal_img.getpalette()[: 255 * 3], dtype=np.uint8).reshape(255, 3)
    small = np.stack([np.array(Image.fromarray(f).quantize(palette=pal_img, dither=Image.Dither.NONE))
                      for f in frames])
    small[:, corner_mask()] = 255
    return small, pal, scene


def upscale(idx):
    return idx.repeat(SCALE, axis=1).repeat(SCALE, axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tz", default=os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata"))
    ap.add_argument("--lat", type=float, default=float(os.environ.get("LANDSCAPE_LAT", 28.61)))
    ap.add_argument("--lon", type=float, default=float(os.environ.get("LANDSCAPE_LON", 77.21)))
    ap.add_argument("--time", help="local time to render, e.g. 2026-12-17T18:05 (default: now)")
    ap.add_argument("--out", default="landscape.gif")
    ap.add_argument("--preview", help="also save one frame as PNG here")
    a = ap.parse_args()

    tz = ZoneInfo(a.tz)
    now = datetime.fromisoformat(a.time).replace(tzinfo=tz) if a.time else datetime.now(tz)
    small, pal, scene = render_clean(now, a.lat, a.lon)
    idx = upscale(small)
    encode_gif(idx, pal, a.out)
    if a.preview:
        fr = idx[F // 3]
        rgb = np.concatenate([pal, [[0, 0, 0]]])[fr]
        Image.fromarray(rgb.astype(np.uint8)).save(a.preview)
    print(f"{a.out}: {now:%Y-%m-%d %H:%M %Z} sun {scene.alt:+.1f}° "
          f"moon {scene.moon_alt:+.1f}° ({scene.illum:.0%} lit) -> {scene.phase()}")


if __name__ == "__main__":
    main()
