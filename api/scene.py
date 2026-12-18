"""Draws the landscape for the current time and saves it to Vercel Blob.

Called in the background by api/landscape.py when the saved drawing is over 10 minutes old,
and by the keep-warm workflow. Rendering takes ~10 s here, which is why viewers never wait on it.
"""
import io
import json
import os
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "landscape"))
import blobstore  # noqa: E402

TZ = os.environ.get("LANDSCAPE_TZ", "Asia/Kolkata")
LAT = float(os.environ.get("LANDSCAPE_LAT", 28.61))
LON = float(os.environ.get("LANDSCAPE_LON", 77.21))
FRESH = 480  # seconds: a drawing newer than this is left alone


def stored():
    try:
        return json.loads(blobstore.get("meta.json", bust=int(time.time())))
    except Exception:
        return {}


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        meta = stored()
        age = time.time() - float(meta["rendered"]) if "rendered" in meta else None
        status = {"stored_age": age}
        if age is None or age > FRESH or "force" in self.path:
            import generate as G   # heavy (numpy, Pillow): only when actually drawing
            now = datetime.now(ZoneInfo(TZ))
            t = time.time()
            idx, pal, scene = G.render_clean(now, LAT, LON)
            buf = io.BytesIO()
            G.encode_gif(G.upscale(idx), pal, buf)
            rendered = int(now.timestamp())
            # Each drawing gets its own name (Blob may serve an overwritten file stale for a minute).
            # Keep the newest two, for readers still holding the previous meta.json; delete the rest.
            path = f"landscape-{rendered}.gif"
            blobstore.put(path, buf.getvalue(), "image/gif", max_age=31536000)
            blobstore.put("meta.json", json.dumps({"rendered": rendered, "path": path}).encode(),
                          "application/json")
            try:
                old = sorted(blobstore.list_paths("landscape"))[:-2]
                if old:
                    blobstore.delete(old)
                status["deleted"] = len(old)
            except Exception as e:
                print("cleanup failed:", repr(e))
            status.update(rendered=now.isoformat(), seconds=round(time.time() - t, 1),
                          bytes=buf.tell(), phase=scene.phase())
        body = json.dumps(status).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
