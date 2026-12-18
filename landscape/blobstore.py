"""Minimal Vercel Blob client (the same HTTP calls @vercel/blob makes) for the rendered landscape."""
import json
import os
import urllib.request

API = "https://vercel.com/api/blob"
API_VERSION = "13"


def _token():
    return os.environ["BLOB_READ_WRITE_TOKEN"]


def store_id():
    return _token().split("_")[3]


def public_url(pathname):
    return f"https://{store_id()}.public.blob.vercel-storage.com/{pathname}"


def put(pathname, data, content_type="application/octet-stream", max_age=60):
    req = urllib.request.Request(f"{API}/?pathname={pathname}", data=data, method="PUT", headers={
        "authorization": f"Bearer {_token()}",
        "x-api-version": API_VERSION,
        "x-vercel-blob-store-id": store_id(),
        "x-vercel-blob-access": "public",
        "x-add-random-suffix": "0",
        "x-allow-overwrite": "1",
        "x-cache-control-max-age": str(max_age),
        "x-content-type": content_type,
        "x-content-length": str(len(data)),
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def get(pathname, timeout=3.0, bust=None):
    url = public_url(pathname) + (f"?v={bust}" if bust is not None else "")
    req = urllib.request.Request(url, headers={"User-Agent": "landscape-clock"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def delete(pathnames):
    body = json.dumps({"urls": [public_url(p) for p in pathnames]}).encode()
    req = urllib.request.Request(f"{API}/delete", data=body, method="POST", headers={
        "authorization": f"Bearer {_token()}",
        "x-api-version": API_VERSION,
        "x-vercel-blob-store-id": store_id(),
        "content-type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.read()


def list_paths(prefix):
    req = urllib.request.Request(f"{API}?prefix={prefix}&limit=1000", headers={
        "authorization": f"Bearer {_token()}",
        "x-api-version": API_VERSION,
        "x-vercel-blob-store-id": store_id(),
    })
    with urllib.request.urlopen(req, timeout=15) as r:
        return [b["pathname"] for b in json.loads(r.read())["blobs"]]
