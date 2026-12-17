#!/usr/bin/env python3
"""Time-aware pixel-art landscape for a GitHub profile README.

Renders a looping GIF whose sky, light, sun and moon match the real time
(and real sun/moon position) at a location. Run it on a schedule (see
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
from PIL import Image

W, H = 200, 100          # low-res canvas
SCALE = 4                # output pixel size
F = 48                   # frames per loop
DELAY = 90               # ms per frame
HOR = 66                 # lake surface line
SUN_LINE = 50            # screen y of a body at altitude 0 (behind mountains)


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(c1[i] + (c2[i] - c1[i]) * t for i in range(3))


def hsh(*a):
    """Deterministic hash -> [0,1)."""
    x = 0x345678
    for v in a:
        x = (x ^ (int(v) * 0x9E3779B1)) & 0xFFFFFFFF
        x = ((x << 13) | (x >> 19)) & 0xFFFFFFFF
        x = (x * 0x85EBCA6B + 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return (x & 0xFFFF) / 65536.0


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0
BAYER_FULL = np.tile(BAYER, (H // 4 + 1, W // 4 + 1))[:H, :W]


def interp_table(table, alt):
    """table: [(alt, colorA, colorB, ...)] sorted by alt -> interpolated colors."""
    if alt <= table[0][0]:
        return list(table[0][1:])
    for row0, row1 in zip(table, table[1:]):
        if alt <= row1[0]:
            t = (alt - row0[0]) / (row1[0] - row0[0])
            return [mix(c0, c1, t) for c0, c1 in zip(row0[1:], row1[1:])]
    return list(table[-1][1:])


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
    y = SUN_LINE - (alt / max(max_alt, 10)) * (SUN_LINE - 12)
    return x, y


# ---------------------------------------------------------------- colour tables
SKY_AM = [  # alt, top, mid, horizon
    (-90, (5, 7, 20), (9, 12, 32), (16, 22, 48)),
    (-18, (5, 7, 20), (9, 12, 32), (18, 24, 54)),
    (-10, (12, 16, 46), (28, 30, 76), (66, 58, 108)),
    (-4, (28, 38, 94), (86, 78, 138), (226, 132, 124)),
    (0, (58, 88, 158), (166, 128, 160), (255, 170, 112)),
    (5, (78, 128, 200), (166, 178, 210), (255, 206, 152)),
    (12, (68, 144, 224), (128, 190, 240), (200, 228, 250)),
    (30, (48, 128, 230), (108, 178, 245), (180, 220, 252)),
    (90, (40, 118, 230), (98, 172, 245), (174, 218, 252)),
]
SKY_PM = [
    (-90, (5, 7, 20), (9, 12, 32), (16, 22, 48)),
    (-18, (5, 7, 20), (9, 12, 32), (18, 24, 54)),
    (-10, (16, 14, 48), (40, 28, 80), (92, 48, 100)),
    (-4, (34, 34, 90), (112, 66, 130), (242, 108, 88)),
    (0, (58, 78, 150), (192, 108, 138), (255, 138, 78)),
    (5, (78, 118, 190), (200, 158, 180), (255, 188, 118)),
    (12, (68, 144, 224), (128, 190, 240), (200, 228, 250)),
    (30, (48, 128, 230), (108, 178, 245), (180, 220, 252)),
    (90, (40, 118, 230), (98, 172, 245), (174, 218, 252)),
]
AMBIENT = [  # light multiplier for the land
    (-90, (0.26, 0.30, 0.52)),
    (-18, (0.26, 0.30, 0.52)),
    (-8, (0.36, 0.34, 0.56)),
    (-2, (0.72, 0.52, 0.56)),
    (3, (1.0, 0.74, 0.62)),
    (10, (1.0, 0.93, 0.86)),
    (25, (1.0, 1.0, 1.0)),
    (90, (1.0, 1.0, 1.0)),
]
CLOUD = [  # lit, shade
    (-90, (46, 54, 90), (26, 30, 58)),
    (-10, (80, 70, 120), (40, 38, 76)),
    (-3, (240, 150, 140), (122, 80, 122)),
    (2, (255, 200, 152), (192, 130, 142)),
    (8, (255, 242, 228), (212, 204, 214)),
    (20, (255, 255, 255), (206, 220, 240)),
    (90, (255, 255, 255), (206, 220, 240)),
]
SUN_COL = [  # disc, glow
    (-5, (255, 110, 60), (255, 120, 80)),
    (0, (255, 150, 80), (255, 160, 100)),
    (8, (255, 220, 150), (255, 210, 150)),
    (25, (255, 250, 220), (255, 245, 215)),
    (90, (255, 252, 235), (255, 250, 230)),
]

PINK = [(170, 66, 104), (214, 104, 140), (240, 150, 178), (255, 196, 214), (255, 235, 242)]
TRUNK = [(59, 36, 24), (92, 58, 38), (128, 84, 58)]
GRASS = [(26, 70, 50), (40, 100, 72), (72, 160, 110), (130, 200, 150)]
DIRT = [(70, 46, 30), (96, 64, 40)]
WOOD = [(82, 52, 34), (122, 80, 50), (150, 102, 64)]
ROOF = [(96, 36, 36), (132, 52, 46), (168, 72, 58)]
STONE = [(90, 92, 100), (130, 132, 140)]
LAMP = (255, 206, 120)
FIREFLY = (220, 255, 130)

# ---------------------------------------------------------------- font 3x5
FONT = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111",
    "3": "111001111001111", "4": "101101111001001", "5": "111100111001111",
    "6": "111100111101111", "7": "111001001001001", "8": "111101111101111",
    "9": "111101111001111", "A": "010101111101101", "B": "110101110101110",
    "C": "011100100100011", "D": "110101101101110", "E": "111100110100111",
    "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "J": "001001001101010", "K": "101101110101101",
    "L": "100100100100111", "M": "101111111101101", "N": "110101101101101",
    "O": "010101101101010", "P": "110101110100100", "Q": "010101101110011",
    "R": "110101110101101", "S": "011100010001110", "T": "111010010010010",
    "U": "101101101101111", "V": "101101101101010", "W": "101101111111101",
    "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
    ":": "000010000010000", ".": "000000000000010", "-": "000000111000000",
    "+": "000010111010000", "/": "001001010100100", " ": "000000000000000",
    "·": "000000010000000", ",": "000000000010100",
}


def text_width(s, scale=1):
    return len(s) * 4 * scale - scale


# ---------------------------------------------------------------- scene build
class Scene:
    def __init__(self, local_dt, lat, lon, label):
        self.local = local_dt
        self.label = label
        utc = local_dt.astimezone(timezone.utc)
        decl, ha = solar(utc, lon)
        self.alt = altitude(lat, decl, ha)
        self.ha = ha
        self.pm = ha > 0
        ha0 = rise_ha(lat, decl)
        max_alt = 90 - abs(lat - math.degrees(decl))
        self.sun_xy = body_screen(ha, ha0, self.alt, max_alt)

        jd = utc.timestamp() / 86400 + 2440587.5
        self.age = (jd - 2451550.1) % SYNODIC
        ph = 2 * math.pi * self.age / SYNODIC
        self.illum = (1 - math.cos(ph)) / 2
        m_ha = ((ha - self.age / SYNODIC * 360) + 180) % 360 - 180
        m_decl = decl * math.cos(ph)
        self.moon_alt = altitude(lat, m_decl, m_ha)
        self.moon_xy = body_screen(m_ha, rise_ha(lat, m_decl), self.moon_alt,
                                   90 - abs(lat - math.degrees(m_decl)))

        alt = self.alt
        top, mid, hor = interp_table(SKY_PM if self.pm else SKY_AM, alt)
        self.sky_top, self.sky_mid, self.sky_hor = top, mid, hor
        amb = interp_table(AMBIENT, alt)[0]
        moon_boost = 0.10 * self.illum * clamp(self.moon_alt / 15) * clamp((-alt - 4) / 8)
        self.amb = np.array([amb[0] + moon_boost * 0.8, amb[1] + moon_boost * 0.9, amb[2] + moon_boost])
        self.cloud_lit, self.cloud_shade = interp_table(CLOUD, alt)
        self.sun_disc, self.sun_glow = interp_table(SUN_COL, alt)
        self.night = clamp((-alt - 3) / 12)          # 0 day -> 1 full night
        self.dark = clamp((-alt + 3) / 8)            # lamps / fireflies
        self.rng = random.Random(1234)
        self._build_static()

    # ---- phase name
    def phase(self):
        a, ha = self.alt, self.ha
        if a < -12:
            return "NIGHT"
        if a < -0.8:
            return "DUSK" if self.pm else "DAWN"
        if a < 8:
            return "SUNSET" if self.pm else "SUNRISE"
        if ha < -18:
            return "MORNING"
        if ha <= 18:
            return "NOON"
        return "AFTERNOON"

    # ---- static backdrop: sky, glow, sun, moon, mountains
    def _build_static(self):
        img = np.zeros((H, W, 3))
        nb = 16
        ys = np.arange(H)[:, None] / (HOR - 1)
        band = np.clip(np.floor(np.clip(ys, 0, 1) * nb + BAYER_FULL), 0, nb) / nb
        top, mid, hor = (np.array(c) for c in (self.sky_top, self.sky_mid, self.sky_hor))
        f = band[..., None]
        lo = top + (mid - top) * np.clip(f / 0.55, 0, 1)
        hi = mid + (hor - mid) * np.clip((f - 0.55) / 0.45, 0, 1)
        img[:] = np.where(f < 0.55, lo, hi)

        # sun glow (also when just below the horizon)
        sx, sy = self.sun_xy
        strength = clamp(1 - abs(self.alt) / 14) * 0.85 + clamp(self.alt / 40) * 0.25
        if strength > 0.02:
            yy, xx = np.mgrid[0:H, 0:W]
            gy = min(sy, SUN_LINE + 6)
            d2 = ((xx - sx) / 1.0) ** 2 + ((yy - gy) * 1.6) ** 2
            g = np.exp(-d2 / (2 * 38.0 ** 2)) * strength
            g = np.floor(g * 7 + BAYER_FULL) / 7
            img += (np.array(self.sun_glow) - img) * np.clip(g, 0, 0.9)[..., None]

        self.stars = []
        r = self.rng
        for i in range(90):
            self.stars.append((r.randrange(W), r.randrange(0, HOR - 8), r.random(),
                               r.choice([1, 1, 2, 3]), r.random() < 0.08))

        # sun disc
        if self.alt > -3:
            self._disc(img, sx, sy, 5.2, self.sun_disc, ring=self.sun_glow)
        # moon
        if self.moon_alt > -2:
            self._moon(img)
        self.sky_only = img.copy()

        # mountains
        self.ridges = []
        hor_c = np.array(self.sky_hor)
        amb = self.amb
        layers = [
            # seed, base, amp, scale, colour, haze, snow
            (11, 40, 15, 0.022, (122, 140, 176), 0.50, True),
            (23, 51, 9, 0.035, (74, 102, 122), 0.30, False),
            (37, 60, 5, 0.06, (46, 86, 64), 0.12, False),
        ]
        for seed, base, amp, sc, col, haze, snow in layers:
            ridge = self._ridge(seed, base, amp, sc)
            self.ridges.append(ridge)
            for x in range(W):
                top_y = int(ridge[x])
                for y in range(max(0, top_y), HOR):
                    dd = y - top_y
                    c = np.array(col) * (1.12 if dd == 0 else 1.0 - min(0.18, dd * 0.012))
                    if snow and y - top_y < 4 and top_y < base - 4:
                        c = np.array((232, 238, 248))
                    if not snow and seed == 37 and hsh(x, y, 5) > 0.7:
                        c = c * 0.8   # forest texture
                    c = c * amb
                    c = c + (hor_c - c) * haze
                    img[y, x] = c
        self.backdrop = img

    def _ridge(self, seed, base, amp, sc):
        r = random.Random(seed)
        pts = [r.uniform(-1, 1) for _ in range(64)]
        out = []
        for x in range(W):
            v = 0
            a = 1.0
            fq = sc
            for o in range(4):
                u = x * fq + o * 7.3
                i = int(math.floor(u))
                t = u - i
                t = t * t * (3 - 2 * t)
                v += a * lerp(pts[i % 64], pts[(i + 1) % 64], t)
                a *= 0.5
                fq *= 2.1
            out.append(base - v * amp)
        return out

    def _disc(self, img, cx, cy, r, col, ring=None):
        R = int(r) + 3
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                x, y = int(round(cx + dx)), int(round(cy + dy))
                if not (0 <= x < W and 0 <= y < HOR):
                    continue
                d = math.hypot(dx, dy)
                if d <= r:
                    img[y, x] = col
                elif ring is not None and d <= r + 1.6 and hsh(dx, dy, 3) > 0.35:
                    img[y, x] = img[y, x] + (np.array(ring) - img[y, x]) * 0.55

    def _moon(self, img):
        mx, my = self.moon_xy
        r = 4.3
        k = math.cos(2 * math.pi * self.age / SYNODIC)
        waxing = self.age < SYNODIC / 2
        vis = clamp((self.moon_alt + 2) / 4) * (0.6 + 0.4 * self.night)
        lit_c = np.array((238, 236, 214))
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                d = math.hypot(dx, dy)
                if d > r:
                    continue
                x, y = int(round(mx + dx)), int(round(my + dy))
                if not (0 <= x < W and 0 <= y < HOR):
                    continue
                nx, ny = dx / r, dy / r
                edge = k * math.sqrt(max(0, 1 - ny * ny))
                lit = nx > edge if waxing else nx < -edge
                base = img[y, x]
                if lit:
                    c = lit_c * (0.92 if hsh(dx, dy, 9) > 0.8 else 1.0)  # craters
                    img[y, x] = base + (c - base) * vis
                elif self.night > 0.5:
                    img[y, x] = base + (lit_c * 0.18 - base * 0.1) * 0.35
        # halo at night
        if self.night > 0.3 and self.illum > 0.3:
            for dy in range(-9, 10):
                for dx in range(-9, 10):
                    d = math.hypot(dx, dy)
                    if r + 1 < d < 9 and hsh(dx, dy, 4) < 0.5 * (1 - d / 9) * self.illum:
                        x, y = int(round(mx + dx)), int(round(my + dy))
                        if 0 <= x < W and 0 <= y < HOR:
                            img[y, x] = img[y, x] * 0.8 + lit_c * 0.2 * vis

    # ---------------------------------------------------------------- per frame
    def render(self, t):
        img = self.backdrop.copy()
        ph = 2 * math.pi * t / F
        sky = self.sky_only

        # stars (only where the sky shows)
        if self.night > 0:
            for (x, y, p, k, big) in self.stars:
                if not np.allclose(img[y, x], sky[y, x]):
                    continue
                b = self.night * (0.55 + 0.45 * math.sin(2 * math.pi * (k * t / F + p)))
                if b < 0.25:
                    continue
                star = np.array((255, 250, 235))
                img[y, x] = img[y, x] + (star - img[y, x]) * b
                if big and b > 0.7:
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        xx, yy = x + dx, y + dy
                        if 0 <= xx < W and 0 <= yy < H:
                            img[yy, xx] = img[yy, xx] + (star - img[yy, xx]) * 0.45 * b
            # shooting star
            if self.night > 0.6 and 8 <= t < 18:
                p = (t - 8) / 10
                x0, y0 = 150 - p * 50, 8 + p * 18
                for j in range(7):
                    xx, yy = int(x0 + j * 2), int(y0 - j * 0.72)
                    if 0 <= xx < W and 0 <= yy < HOR:
                        a = (1 - j / 7) * (1 - abs(p - 0.5))
                        img[yy, xx] = img[yy, xx] + (np.array((255, 255, 240)) - img[yy, xx]) * a

        # clouds
        lit, shade = np.array(self.cloud_lit), np.array(self.cloud_shade)
        cover = 0.55 + 0.45 * (1 - self.night)
        for i, (cx, cy, puffs, amp, k) in enumerate(self.clouds):
            ox = cx + amp * math.sin(k * ph + i)
            for (dx, dy, c) in puffs:
                x, y = int(round(ox + dx)), cy + dy
                if 0 <= x < W and 0 <= y < HOR - 4:
                    col = lit if c == 2 else shade if c == 0 else (lit + shade) / 2
                    img[y, x] = img[y, x] + (col - img[y, x]) * cover

        # birds by day
        if self.alt > 4:
            for i in range(4):
                bx = 74 + i * 9 + 3 * math.sin(ph + i * 1.7)
                by = 30 + (i % 2) * 4 + 2 * math.sin(2 * ph + i)
                up = ((t // 3) + i) % 2 == 0
                pts = [(-2, -1), (-1, 0), (0, 0), (1, 0), (2, -1)] if up else \
                      [(-2, 1), (-1, 0), (0, 0), (1, 0), (2, 1)]
                for dx, dy in pts:
                    self._px(img, bx + dx, by + dy, (40, 40, 52), lit_=False)

        # lake: reflection of everything above
        self._lake(img, t)

        # foreground
        self._shores(img, t)
        self._cabin(img, t)
        self._tree(img, t)
        self._petals(img, t)
        self._fireflies(img, t)
        self._text(img)
        return img

    def _px(self, img, x, y, col, lit_=True, a=1.0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < W and 0 <= y < H:
            c = np.array(col, dtype=float)
            if lit_:
                c = c * self.amb
            img[y, x] = img[y, x] + (c - img[y, x]) * a

    def _lake(self, img, t):
        water = np.array(mix(self.sky_top, (8, 26, 44), 0.55))
        src = img.copy()
        for y in range(HOR, H):
            d = y - HOR
            sy = HOR - 1 - d
            wob = int(round(1.3 * math.sin(d * 1.1 + 2 * math.pi * 2 * t / F)))
            row = np.roll(src[sy], wob, axis=0)
            depth = d / (H - HOR)
            c = row * 0.58 + water * 0.42
            c *= (1 - 0.28 * depth)
            img[y] = c
            # shimmer lines
            for x in range(W):
                if hsh(x // 4, y, t // 2) > 0.965:
                    img[y, x] = img[y, x] + (np.array(self.sky_hor) - img[y, x]) * 0.35
        # sun / moon streak
        for (bx, by), alt, col, ok in (
            (self.sun_xy, self.alt, self.sun_disc, self.alt > -1),
            (self.moon_xy, self.moon_alt, (238, 236, 214), self.moon_alt > 0 and self.night > 0.2),
        ):
            if not ok:
                continue
            for y in range(HOR + 1, H):
                w = 1 + (y - HOR) * 0.12
                for x in range(int(bx - w), int(bx + w) + 1):
                    if 0 <= x < W and hsh(x, y, t // 2) > 0.62:
                        img[y, x] = img[y, x] + (np.array(col) - img[y, x]) * 0.5

    # land outlines
    LEFT = [(0, 68), (18, 68), (40, 70), (56, 73), (68, 79), (76, 88), (80, 100)]
    RIGHT = [(126, 100), (134, 86), (146, 78), (164, 75), (200, 74)]

    @staticmethod
    def _curve(pts, x):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(1, (x1 - x0))
        return None

    def _shores(self, img, t):
        ph = 2 * math.pi * t / F
        for side in (self.LEFT, self.RIGHT):
            for x in range(W):
                top = self._curve(side, x)
                if top is None:
                    continue
                top = int(round(top))
                for y in range(top, H):
                    d = y - top
                    if d == 0:
                        c = GRASS[3] if hsh(x, 1) > 0.5 else GRASS[2]
                    elif d < 3:
                        c = GRASS[2] if hsh(x, y) > 0.4 else GRASS[1]
                    elif d < 5:
                        c = GRASS[1] if hsh(x, y, 2) > 0.45 else GRASS[0]
                    else:
                        c = GRASS[0] if hsh(x, y, 3) > 0.08 else GRASS[1]
                    self._px(img, x, y, c)
                # shoreline foam where land meets the lake
                if top >= HOR and hsh(x, 9) > 0.3:
                    self._px(img, x, top - 1, (200, 220, 230), a=0.25)
                # tufts + flowers
                if hsh(x, 7) > 0.7:
                    s = 1 if math.sin(ph + x * 0.5) > 0.4 else 0
                    hgt = 1 + int(hsh(x, 8) * 2)
                    for j in range(hgt):
                        self._px(img, x + (s if j == hgt - 1 else 0), top - 1 - j, GRASS[3 if j == hgt - 1 else 2])
                elif hsh(x, 10) > 0.93:
                    self._px(img, x, top - 1, (255, 240, 120) if hsh(x, 11) > 0.5 else (250, 250, 255))
        # little dock on the right shore
        for x in range(116, 136):
            self._px(img, x, 84, WOOD[2] if x % 3 else WOOD[1])
            self._px(img, x, 85, WOOD[0])
        for x in (117, 123, 129):
            for y in range(86, 90):
                self._px(img, x, y, WOOD[0], a=0.9 - (y - 86) * 0.2)

    def _cabin(self, img, t):
        x0, base = 158, 75
        w, hgt = 16, 9
        for y in range(base - hgt, base):
            for x in range(x0, x0 + w):
                plank = (y - base) % 2 == 0
                c = WOOD[1] if not plank else WOOD[0]
                if x == x0 or x == x0 + w - 1:
                    c = WOOD[0]
                self._px(img, x, y, c)
        # roof
        for i in range(8):
            y = base - hgt - 1 - i
            for x in range(x0 - 2 + i, x0 + w + 2 - i):
                c = ROOF[2] if x < x0 + w / 2 - 1 else ROOF[1]
                if i == 0:
                    c = ROOF[0]
                self._px(img, x, y, c)
        # chimney
        cx = x0 + w - 5
        for y in range(base - hgt - 9, base - hgt - 3):
            for x in (cx, cx + 1):
                self._px(img, x, y, STONE[1] if x == cx else STONE[0])
        # door
        for y in range(base - 5, base):
            for x in (x0 + 3, x0 + 4):
                self._px(img, x, y, WOOD[0])
        # windows: lit when it is dark
        lamp_on = self.dark > 0.2
        for wx in (x0 + 8, x0 + 11):
            for y in range(base - 6, base - 3):
                for x in (wx, wx + 1):
                    if lamp_on:
                        flick = 0.9 + 0.1 * math.sin(2 * math.pi * 3 * t / F + wx)
                        self._px(img, x, y, tuple(c * flick for c in LAMP), lit_=False)
                    else:
                        self._px(img, x, y, (150, 186, 210))
        if lamp_on:
            gx, gy = x0 + 10, base - 4
            for dy in range(-8, 9):
                for dx in range(-10, 11):
                    d = math.hypot(dx, dy * 1.3)
                    if 2 < d < 10 and hsh(dx, dy, 6) < (1 - d / 10) * 0.55 * self.dark:
                        x, y = gx + dx, gy + dy
                        if 0 <= x < W and 0 <= y < H:
                            img[y, x] = img[y, x] * 0.75 + np.array(LAMP) * 0.25
        # smoke
        for i in range(5):
            p = (t / F + i / 5) % 1.0
            sx = cx + 0.5 + p * 9 + 1.2 * math.sin(2 * math.pi * (p * 2 + i * 0.3))
            sy = base - hgt - 10 - p * 22
            r = 0.6 + p * 1.8
            col = np.array((200, 200, 205)) * self.amb
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if math.hypot(dx, dy) <= r:
                        x, y = int(round(sx + dx)), int(round(sy + dy))
                        if 0 <= x < W and 0 <= y < H:
                            img[y, x] = img[y, x] + (col - img[y, x]) * (0.55 * (1 - p))

    # ---- sakura tree (procedural, built once)
    def _build_tree(self):
        r = random.Random(11)
        self.tree_base = (30, 68)
        segs, tips = [], []

        def grow(x, y, ang, ln, th, depth):
            x1, y1 = x + math.cos(ang) * ln, y + math.sin(ang) * ln
            segs.append((x, y, x1, y1, th))
            if depth == 0 or ln < 3:
                tips.append((x1, y1))
                return
            n = 2 if r.random() < 0.7 else 3
            for i in range(n):
                s = r.uniform(0.3, 0.65)
                a = ang + (s if i == 0 else -s if i == 1 else r.uniform(-0.15, 0.15))
                grow(x1, y1, a, ln * r.uniform(0.66, 0.8), max(1, th - 0.9), depth - 1)
            if depth <= 3:
                tips.append((x1, y1))

        grow(*self.tree_base, -math.pi / 2 - 0.1, 12, 4, 5)
        blobs = [(tx + r.uniform(-1.5, 1.5), ty + r.uniform(-1.5, 1), r.uniform(3.2, 5.6), r.random())
                 for tx, ty in tips]
        for (x0, y0, x1, y1, th) in segs:
            if th <= 2.5 and r.random() < 0.5:
                blobs.append(((x0 + x1) / 2, (y0 + y1) / 2, r.uniform(3.4, 5.0), r.random()))
        blobs.sort(key=lambda b: -b[1])
        px = []
        for (bx, by, rad, sd) in blobs:
            pts = []
            R = int(rad) + 1
            for dy in range(-R, R + 1):
                for dx in range(-R, R + 1):
                    d = math.hypot(dx, dy * 1.15) / rad
                    n = hsh(dx, dy, sd * 1000)
                    if d > 1 - 0.22 * n:
                        continue
                    light = (-dx - dy * 1.3) / (rad * 1.6) + 0.5 - 0.35 * d + 0.25 * (n - 0.5)
                    pts.append((dx, dy, PINK[min(4, max(0, int((light + 0.2) * 3.9)))]))
            px.append(pts)
        self.tree = (segs, blobs, px)
        self.tree_h = self.tree_base[1] - min(b[1] - b[2] for b in blobs)

    def _sway(self, y, t):
        k = max(0.0, (self.tree_base[1] - y) / self.tree_h) ** 1.6
        ph = 2 * math.pi * t / F
        return k * (1.4 * math.sin(ph) + 0.4 * math.sin(2 * ph + 1))

    def _tree(self, img, t):
        segs, blobs, px = self.tree
        for (x0, y0, x1, y1, th) in segs:
            steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
            for i in range(steps + 1):
                f = i / steps
                x = x0 + (x1 - x0) * f
                y = y0 + (y1 - y0) * f
                x += self._sway(y, t)
                rad = th / 2
                R = int(math.ceil(rad))
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        if dx * dx + dy * dy <= rad * rad + 0.3:
                            c = TRUNK[2] if dx < -rad * 0.3 else TRUNK[0] if dx > rad * 0.35 else TRUNK[1]
                            self._px(img, x + dx, y + dy, c if th >= 2 else TRUNK[1])
        for (bx, by, rad, s), pts in zip(blobs, px):
            ox = bx + self._sway(by, t)
            for dx, dy, c in pts:
                self._px(img, ox + dx + 1, by + dy + 1, PINK[0])
        for (bx, by, rad, s), pts in zip(blobs, px):
            ox = bx + self._sway(by, t)
            for dx, dy, c in pts:
                self._px(img, ox + dx, by + dy, c)

    def _petals(self, img, t):
        for pt in self.petals:
            p = (pt["k"] * t / F + pt["off"]) % 1.0
            if p < 0.05:
                continue
            x = pt["x0"] + p * pt["drift"] + pt["wob"] * math.sin(2 * math.pi * (2 * p + pt["wph"]))
            y = pt["y0"] + p * pt["fall"]
            ground = self._curve(self.LEFT, x)
            limit = ground - 1 if ground is not None else H - 4
            if y >= limit:
                if ground is None and y < H:     # floating on the lake
                    self._px(img, x, min(y, H - 1), PINK[3], a=0.7)
                    continue
                self._px(img, x, limit, PINK[3])
                continue
            self._px(img, x, y, pt["col"])
            if int(p * 24 + pt["wph"] * 7) % 3 == 0:
                self._px(img, x + 1, y, PINK[1])

    def _fireflies(self, img, t):
        if self.dark < 0.25:
            return
        for i, (x0, y0, ax, ay, kx, ky, ph0) in enumerate(self.flies):
            x = x0 + ax * math.sin(2 * math.pi * kx * t / F + ph0)
            y = y0 + ay * math.sin(2 * math.pi * ky * t / F + ph0 * 1.7)
            b = 0.5 + 0.5 * math.sin(2 * math.pi * 2 * t / F + ph0 * 3)
            if b * self.dark < 0.3:
                continue
            self._px(img, x, y, FIREFLY, lit_=False, a=b)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                self._px(img, x + dx, y + dy, FIREFLY, lit_=False, a=0.25 * b)

    def _text(self, img):
        dt = self.local
        hh = dt.strftime("%I:%M %p").lstrip("0")
        line2 = f"{self.label} · {self.phase()}"
        line3 = dt.strftime("%a %d %b").upper()
        y = 5
        for s, sc in ((hh, 2), (line2, 1), (line3, 1)):
            self._draw_text(img, W - 6 - text_width(s, sc), y, s, sc)
            y += 5 * sc + 3

    def _draw_text(self, img, x0, y0, s, sc):
        white = np.array((246, 246, 250))
        for ch_i, ch in enumerate(s):
            g = FONT.get(ch, FONT[" "])
            for gy in range(5):
                for gx in range(3):
                    if g[gy * 3 + gx] != "1":
                        continue
                    for sy in range(sc):
                        for sx in range(sc):
                            x = x0 + ch_i * 4 * sc + gx * sc + sx
                            y = y0 + gy * sc + sy
                            for (ox, oy, c, a) in ((1, 1, np.zeros(3), 0.55), (0, 0, white, 1.0)):
                                xx, yy = x + ox, y + oy
                                if 0 <= xx < W and 0 <= yy < H:
                                    img[yy, xx] = img[yy, xx] + (c - img[yy, xx]) * a

    def prepare(self):
        r = random.Random(99)
        self.clouds = []
        for i in range(6):
            cx = 20 + i * 34 + r.uniform(-8, 8)
            cy = r.randint(10, 32)
            puffs = {}
            for _ in range(r.randint(3, 6)):
                px_, py_ = r.uniform(-9, 9), r.uniform(-1.5, 1.5)
                pr = r.uniform(2.5, 4.5)
                for dy in range(-5, 6):
                    for dx in range(-6, 7):
                        if math.hypot(dx, dy * 1.5) <= pr:
                            puffs[(int(px_ + dx), int(py_ + dy))] = 1
            out = []
            for (dx, dy) in puffs:
                above = (dx, dy - 1) in puffs
                below = (dx, dy + 1) in puffs
                c = 2 if not above else 0 if not below else 1
                if dy > 1:
                    c = min(c, 0) if below is False else 1 if c == 2 else c
                out.append((dx, dy, c))
            self.clouds.append((cx, cy, out, r.uniform(1.0, 2.5), r.choice([1, 1, 2])))
        self._build_tree()
        segs, blobs, _ = self.tree
        self.petals = []
        for i in range(22):
            bx, by, br, _ = r.choice(blobs)
            x0 = bx + r.uniform(-br, br)
            y0 = by + r.uniform(-br * 0.4, br * 0.5)
            self.petals.append(dict(x0=x0, y0=y0, k=r.choice([1, 1, 2]), off=r.random(),
                                    drift=r.uniform(10, 34), wob=r.uniform(1, 2.5), wph=r.random(),
                                    fall=r.uniform(26, 40), col=r.choice([PINK[2], PINK[3], PINK[4]])))
        self.flies = [(r.uniform(5, 80) if i % 2 else r.uniform(140, 198), r.uniform(58, 80),
                       r.uniform(2, 6), r.uniform(1, 3), r.choice([1, 2]), r.choice([1, 2, 3]),
                       r.uniform(0, 6.28)) for i in range(16)]


def corner_mask():
    m = np.zeros((H, W), dtype=bool)
    rad = 4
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
    ap.add_argument("--preview", help="also save first frame as PNG here")
    a = ap.parse_args()

    tz = ZoneInfo(a.tz)
    now = datetime.fromisoformat(a.time).replace(tzinfo=tz) if a.time else datetime.now(tz)
    label = (a.label or now.tzname() or a.tz).upper()

    scene = Scene(now, a.lat, a.lon, label)
    scene.prepare()
    frames = [np.clip(scene.render(t), 0, 255).astype(np.uint8) for t in range(F)]

    # one shared 255-colour palette, index 255 reserved for transparent corners
    strip = Image.fromarray(np.concatenate(frames[:: max(1, F // 12)], axis=0))
    pal_img = strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    mask = corner_mask()
    out = []
    for fr in frames:
        q = Image.fromarray(fr).quantize(palette=pal_img, dither=Image.Dither.NONE)
        arr = np.array(q)
        arr[mask] = 255
        q = Image.new("P", (W, H))
        q.frombytes(arr.astype(np.uint8).tobytes())
        pal = pal_img.getpalette()[: 255 * 3] + [0, 0, 0]
        q.putpalette(pal)
        out.append(q.resize((W * SCALE, H * SCALE), Image.NEAREST))
    out[0].save(a.out, save_all=True, append_images=out[1:], duration=DELAY, loop=0,
                transparency=255, disposal=1, optimize=False)
    if a.preview:
        Image.fromarray(frames[F // 3]).resize((W * SCALE, H * SCALE), Image.NEAREST).save(a.preview)
    print(f"{a.out}: {now:%Y-%m-%d %H:%M} {label} sun {scene.alt:+.1f}° "
          f"moon {scene.moon_alt:+.1f}° ({scene.illum:.0%} lit) -> {scene.phase()}")


if __name__ == "__main__":
    main()
