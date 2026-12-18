"""Live profile landscape: the scene for the current time in India, pure art, no text.

Vercel's CDN keeps the GIF for 8 minutes and then refreshes it in the background while still
serving the previous one (stale-while-revalidate), so viewers rarely wait on a render. Browsers
and GitHub's image proxy are told not to cache it, so the profile picks up each new scene.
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
FRESH = 480  # seconds a rendered scene is reused

_cache = {"at": 0.0, "gif": None}


def landscape():
    """The GIF, reused by a warm instance while it is fresh."""
    if _cache["gif"] is None or time.time() - _cache["at"] > FRESH:
        now = datetime.now(ZoneInfo(TZ))
        idx, pal, _ = G.render_clean(now, LAT, LON)
        buf = io.BytesIO()
        G.encode_gif(G.upscale(idx), pal, buf)
        _cache.update(at=time.time(), gif=buf.getvalue())
    return _cache["gif"]


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        t = time.time()
        try:
            body = landscape()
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
        self.send_header("Cache-Control", "no-cache, max-age=0")
        self.send_header("Vercel-CDN-Cache-Control", f"max-age={FRESH}, stale-while-revalidate=86400")
        self.send_header("Server-Timing", f"render;dur={(time.time() - t) * 1000:.0f}")
        self.end_headers()
        self.wfile.write(body)
