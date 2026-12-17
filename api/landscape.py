"""Live clock for the profile landscape.

GitHub Actions pre-renders the animated scene every 10 minutes (frames.npz on the `output`
branch, without the clock). This function stamps the exact current time onto those frames on
every request, so the clock is right whenever someone opens the profile.
"""
import io
import os
import sys
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import generate as G  # noqa: E402

REPO = "sukhijashivansh/sukhijashivansh"
FRAMES_URL = f"https://raw.githubusercontent.com/{REPO}/output/frames.npz"
FALLBACK_URL = f"https://raw.githubusercontent.com/{REPO}/output/landscape.gif"
TZ = os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata")
LAT = float(os.environ.get("LANDSCAPE_LAT", 28.61))
LON = float(os.environ.get("LANDSCAPE_LON", 77.21))

_cache = {"checked": 0.0, "etag": None, "idx": None, "pal": None}


def frames():
    """Clock-free frames, re-checked against GitHub at most once a minute."""
    if _cache["idx"] is not None and time.time() - _cache["checked"] < 60:
        return _cache["idx"], _cache["pal"]
    req = urllib.request.Request(FRAMES_URL, headers={"User-Agent": "landscape-clock"})
    if _cache["etag"]:
        req.add_header("If-None-Match", _cache["etag"])
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            d = np.load(io.BytesIO(r.read()))
            _cache.update(idx=d["idx"], pal=d["pal"].astype(np.float32), etag=r.headers.get("ETag"))
    except urllib.error.HTTPError as e:
        if e.code != 304 or _cache["idx"] is None:
            raise
    _cache["checked"] = time.time()
    return _cache["idx"], _cache["pal"]


def render(now):
    idx, pal = frames()
    label = (os.environ.get("LANDSCAPE_LABEL") or now.tzname() or TZ).upper()
    over = np.asarray(G.text_layer(now, label, G.phase_at(now, LAT, LON)))
    alpha = over[..., 3]
    ys, xs = np.nonzero(alpha)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = alpha[y0:y1, x0:x1].astype(np.float32) / 255
    col = over[y0:y1, x0:x1, :3].astype(np.float32)
    m = (a > 0)
    out = idx.copy()
    region = out[:, y0:y1, x0:x1]
    sel = region[:, m]                                   # (frames, n) palette indices
    keep = sel == 255                                    # transparent corners stay as they are
    rgb = pal[np.minimum(sel, 254)]
    rgb = rgb * (1 - a[m][None, :, None]) + col[m][None] * a[m][None, :, None]
    rgb = np.round(rgb).astype(np.int32)
    keys = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    uc = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.float32)
    near = np.argmin(((uc[:, None, :] - pal[None]) ** 2).sum(-1), axis=1).astype(np.uint8)
    new = near[inv.reshape(keys.shape)]
    region[:, m] = np.where(keep, sel, new)
    buf = io.BytesIO()
    G.encode_gif(out, pal, buf)
    return buf.getvalue()


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body = render(datetime.now(ZoneInfo(TZ)))
        except Exception as e:  # never show a broken image: fall back to the pre-rendered GIF
            print("render failed:", repr(e))
            self.send_response(302)
            self.send_header("Location", FALLBACK_URL)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, max-age=0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/gif")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, max-age=0")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(body)
