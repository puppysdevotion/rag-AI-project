"""Restore the 17 official snapshots listed in sources.json."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
import requests

BASE = "https://hz.xidian.edu.cn/"
CACHE = Path("data/sources")
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))


def snapshot(item):
    return CACHE / urlsplit(item["source_url"]).path.lstrip("/")


def verify(item, data):
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Source changed; review before updating: " + item["source_url"])


if __name__ == "__main__":
    for item in SOURCES:
        path = snapshot(item)
        if path.exists():
            verify(item, path.read_bytes())
            continue
        response = requests.get(item["source_url"], timeout=30)
        response.raise_for_status()
        verify(item, response.content)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)

