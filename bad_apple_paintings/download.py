"""Download painting images listed in the manifests."""
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

from tqdm import tqdm

from . import http
from .catalog import load_manifests
from .config import HD_NEEDED, PAINTINGS, PAINTINGS_HD


def fetch(item, size, folder):
    """Save ``item[size]`` as folder/<id>.jpg. Returns a short status for the summary."""
    dest = folder / f"{item['id']}.jpg"
    if dest.exists():
        return "already there"
    response = http.get(item[size])
    if response is None:
        return "failed"
    if response.status_code == 200 and response.headers.get("content-type", "").startswith("image"):
        dest.write_bytes(response.content)
        return "ok"
    return f"http {response.status_code}"


def download(items, size, folder, threads):
    """Fetch every item, a few at a time, and return a Counter of statuses."""
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(threads) as pool:
        statuses = pool.map(lambda item: fetch(item, size, folder), items)
        return Counter(tqdm(statuses, total=len(items), mininterval=10))


def download_small(sources=None):
    """Thumbnails of every painting. Wikimedia rate-limits hard, so it gets 2 threads instead of 8."""
    items = load_manifests(sources)
    threads = 2 if any(item["id"].startswith("wd-") for item in items) else 8
    return download(items, "small", PAINTINGS, threads)


def download_hd():
    """Large images of the paintings the render shows in big cells (listed by the render in hd_needed.json)."""
    wanted = set(json.loads(HD_NEEDED.read_text()))
    items = [item for item in load_manifests() if item["id"] in wanted]
    return download(items, "hd", PAINTINGS_HD, threads=2)
