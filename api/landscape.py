"""Live profile landscape: serves the latest drawing saved in Vercel Blob (see api/scene.py).

Never draws on the request path, so it answers in well under a second (GitHub's image proxy
gives up after ~5 s). When the saved drawing is over 10 minutes old it asks api/scene.py to
draw a new one in the background and serves the current one meanwhile.
"""
import json
import os
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import blobstore  # noqa: E402

SCENE_URL = os.environ.get("LANDSCAPE_SCENE_URL", "https://landscape-clock.vercel.app/api/scene")
FALLBACK_URL = "https://raw.githubusercontent.com/sukhijashivansh/sukhijashivansh/output/landscape.gif"
STALE = 600

_cache = {"checked": 0.0, "rendered": 0, "gif": None, "nudged": 0.0}


def nudge():
    """Ask api/scene.py to draw a new landscape, without waiting for it."""
    if time.time() - _cache["nudged"] < 60:
        return
    _cache["nudged"] = time.time()
    try:
        urllib.request.urlopen(urllib.request.Request(SCENE_URL, headers={"User-Agent": "landscape-clock"}),
                               timeout=1.0)
    except Exception:
        pass   # timing out is expected: the drawing carries on without us


def landscape():
    """The latest saved GIF, re-checked at most every 30 s per instance."""
    if _cache["gif"] is None or time.time() - _cache["checked"] > 30:
        _cache["checked"] = time.time()
        try:
            meta = json.loads(blobstore.get("meta.json", timeout=2.0, bust=int(time.time())))
            if int(meta["rendered"]) != _cache["rendered"]:
                _cache.update(gif=blobstore.get(meta["path"], timeout=3.0), rendered=int(meta["rendered"]))
        except Exception:
            if _cache["gif"] is None:
                raise
            print("refresh failed; serving the drawing already held")
    if time.time() - _cache["rendered"] > STALE:
        nudge()
    return _cache["gif"]


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        t = time.time()
        try:
            body = landscape()
        except Exception as e:  # never show a broken image: fall back to the pre-rendered GIF
            print("serve failed:", repr(e))
            nudge()
            self.send_response(302)
            self.send_header("Location", FALLBACK_URL)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, max-age=0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/gif")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache, max-age=0")
        self.send_header("Access-Control-Allow-Origin", "*")   # lets pages read its colours
        self.send_header("Server-Timing", f"serve;dur={(time.time() - t) * 1000:.0f}")
        self.end_headers()
        self.wfile.write(body)
