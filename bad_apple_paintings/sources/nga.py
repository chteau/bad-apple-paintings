"""National Gallery of Art (Washington) open data: every open-access painting with a primary image.

The NGA publishes its collection as CSV files on GitHub and serves images through IIIF, all CC0.
"""
import csv
import json
import sys

from .. import http
from ..config import DATA, RAW

CSV_BASE = "https://github.com/NationalGalleryOfArt/opendata/raw/main/data/"
FILES = {"nga_objects.csv": "objects.csv", "nga_images.csv": "published_images.csv"}


def fetch_csvs():
    """Download the two catalogue CSVs into data/raw, unless already there."""
    RAW.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        if not (RAW / local).exists():
            response = http.get(CSV_BASE + remote, timeout=600)
            response.raise_for_status()
            (RAW / local).write_bytes(response.content)


def build():
    """Write data/manifest_nga.jsonl and return the number of paintings."""
    fetch_csvs()
    csv.field_size_limit(sys.maxsize)
    with open(RAW / "nga_objects.csv", encoding="utf-8") as f:
        paintings = {row["objectid"]: row for row in csv.DictReader(f) if row["classification"] == "Painting"}
    count = 0
    with open(RAW / "nga_images.csv", encoding="utf-8") as f, \
            open(DATA / "manifest_nga.jsonl", "w", encoding="utf-8") as out:
        for image in csv.DictReader(f):
            painting = paintings.get(image["depictstmsobjectid"])
            if not painting or image["viewtype"] != "primary" or image["openaccess"] != "1":
                continue
            iiif = image["iiifurl"]
            out.write(json.dumps({
                "id": f"nga-{painting['objectid']}",
                "title": painting["title"],
                "artist": painting["attribution"],
                "fame": 0,
                "small": f"{iiif}/full/!640,640/0/default.jpg",
                "hd": f"{iiif}/full/!2000,2000/0/default.jpg",
            }, ensure_ascii=False) + "\n")
            count += 1
    return count
