"""Live profile landscape.

Renders the animated scene for the current time (sun, moon, sky), keeps it for up to
10 minutes per instance, and stamps the exact current time on it for every request.
GitHub's scheduled workflows are too unreliable to keep a pre-rendered scene fresh,
so the scene is drawn here.
"""
import io
import os
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import generate as G  # noqa: E402

FALLBACK_URL = "https://raw.githubusercontent.com/sukhijashivansh/sukhijashivansh/output/landscape.gif"
TZ = os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata")
LAT = float(os.environ.get("LANDSCAPE_LAT", 28.61))
LON = float(os.environ.get("LANDSCAPE_LON", 77.21))
MAX_AGE = 600  # seconds a rendered scene is reused

_cache = {"at": 0.0, "idx": None, "pal": None}


def render(now):
    label = (os.environ.get("LANDSCAPE_LABEL") or now.tzname() or TZ).upper()
    if _cache["idx"] is None or time.time() - _cache["at"] > MAX_AGE:
        idx, pal, _ = G.render_clean(now, LAT, LON, label)
        _cache.update(at=time.time(), idx=idx, pal=pal)
    out = G.stamp_clock(_cache["idx"], _cache["pal"], now, label)
    buf = io.BytesIO()
    G.encode_gif(out, _cache["pal"], buf)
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
