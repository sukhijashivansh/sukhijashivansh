"""Live profile landscape: the cached scene (api/scene.py) with the exact time stamped on it."""
import io
import os
import sys
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import generate as G  # noqa: E402

SCENE_URL = os.environ.get("LANDSCAPE_SCENE_URL", "https://landscape-clock.vercel.app/api/scene")
FALLBACK_URL = "https://raw.githubusercontent.com/sukhijashivansh/sukhijashivansh/output/landscape.gif"
TZ = os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata")

_cache = {"at": 0.0, "idx": None, "pal": None}
_timing = {}


def scene():
    """Scene from the CDN, re-checked at most every 30 s per instance."""
    if _cache["idx"] is None or time.time() - _cache["at"] > 30:
        t = time.time()
        req = urllib.request.Request(SCENE_URL, headers={"User-Agent": "landscape-clock"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = np.load(io.BytesIO(r.read()))
            _cache.update(at=time.time(), idx=G.upscale(d["idx"]), pal=d["pal"])
        _timing["scene"] = time.time() - t
    return _cache["idx"], _cache["pal"]


def render(now):
    _timing.clear()
    idx, pal = scene()
    label = (os.environ.get("LANDSCAPE_LABEL") or now.tzname() or TZ).upper()
    t = time.time()
    out = G.stamp_clock(idx, pal, now, label)
    buf = io.BytesIO()
    G.encode_gif(out, pal, buf)
    _timing["gif"] = time.time() - t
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
        self.send_header("Server-Timing", ", ".join(f"{k};dur={v * 1000:.0f}" for k, v in _timing.items()))
        self.end_headers()
        self.wfile.write(body)
