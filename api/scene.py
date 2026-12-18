"""The clock-free animated scene for the current time, as a compressed .npz.

The CDN caches this response and refreshes it in the background (stale-while-revalidate),
so the ~10 s render never sits in front of a viewer. api/landscape.py stamps the clock on it.
"""
import io
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import generate as G  # noqa: E402

TZ = os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata")
LAT = float(os.environ.get("LANDSCAPE_LAT", 28.61))
LON = float(os.environ.get("LANDSCAPE_LON", 77.21))


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        now = datetime.now(ZoneInfo(TZ))
        idx, pal, _ = G.render_clean(now, LAT, LON, now.tzname() or TZ)
        buf = io.BytesIO()
        np.savez_compressed(buf, idx=idx, pal=pal, rendered=np.array(now.timestamp()))
        body = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        # fresh for 8 minutes, then served stale while the CDN re-renders in the background
        self.send_header("Cache-Control", "public, s-maxage=480, stale-while-revalidate=86400")
        self.end_headers()
        self.wfile.write(body)
