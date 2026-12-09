"""Famous public-domain paintings from Wikidata, with images from Wikimedia Commons.

"Famous" means an article in at least 4 Wikipedia language editions. "Public domain" means every known
creator died before 1926 (or the creator is unknown). Paintings that Wikidata tags as nudes (depicts or
genre) are dropped here; titles are filtered again later, see ``catalog``.
"""
import csv
import io
import json
import time

from .. import http
from ..config import DATA, RAW

ENDPOINT = "https://query.wikidata.org/sparql"
MIN_SITELINKS = 4
LAST_DEATH_YEAR = 1925
NUDE_TAGS = ("Q40446", "Q1306358", "Q162492")  # nude, nude art, female nude

FAMOUS_QUERY = f"""
SELECT ?item ?image ?sl ?death ?creator WHERE {{
  ?item wdt:P31 wd:Q3305213; wikibase:sitelinks ?sl.
  FILTER(?sl >= {MIN_SITELINKS})
  ?item wdt:P18 ?image.
  OPTIONAL {{ ?item wdt:P170 ?creator. ?creator wdt:P570 ?death. }}
}}"""

LABELS_QUERY = """
SELECT ?item ?itemLabel ?creatorLabel ?nude WHERE {
  VALUES ?item { %s }
  OPTIONAL { ?item wdt:P170 ?creator. }
  BIND(EXISTS { ?item wdt:P180|wdt:P136 ?tag. VALUES ?tag { %s } } AS ?nude)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "fr,en". }
}"""


def sparql(query):
    """Run a SPARQL query and return its rows as dicts."""
    response = http.get(ENDPOINT, params={"query": query}, headers={"Accept": "text/csv"}, timeout=300)
    response.raise_for_status()
    return list(csv.DictReader(io.StringIO(response.text)))


def qid(uri):
    return uri.rsplit("/", 1)[-1]


def famous_paintings():
    """QID -> {image, fame} for famous paintings whose creators all died before 1926."""
    cache = RAW / "wd_famous.csv"
    if not cache.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        rows = sparql(FAMOUS_QUERY)
        with open(cache, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["item", "image", "sl", "death", "creator"])
            writer.writeheader()
            writer.writerows(rows)
    with open(cache, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    paintings, too_recent = {}, set()
    for row in rows:
        item = qid(row["item"])
        paintings.setdefault(item, {"image": row["image"], "fame": int(row["sl"])})
        year = row["death"][:4]  # can also be a blank-node URI ("unknown value")
        if year.isdigit() and int(year) > LAST_DEATH_YEAR:
            too_recent.add(item)
    return {item: p for item, p in paintings.items() if item not in too_recent}


def labels(items, batch=400):
    """QID -> {title, artists, nude}, fetched in batches (titles in French, else English)."""
    tags = " ".join("wd:" + t for t in NUDE_TAGS)
    out, items = {}, list(items)
    for start in range(0, len(items), batch):
        values = " ".join("wd:" + q for q in items[start:start + batch])
        for row in sparql(LABELS_QUERY % (values, tags)):
            entry = out.setdefault(qid(row["item"]), {"title": row["itemLabel"], "artists": set(), "nude": False})
            if row["creatorLabel"]:
                entry["artists"].add(row["creatorLabel"])
            entry["nude"] |= row["nude"] == "true"
        time.sleep(1)
    return out


def build():
    """Write data/manifest_wd.jsonl and return the number of paintings."""
    paintings = famous_paintings()
    info = labels(paintings)
    count = 0
    with open(DATA / "manifest_wd.jsonl", "w", encoding="utf-8") as out:
        for item, painting in paintings.items():
            entry = info.get(item)
            if entry is None or entry["nude"]:
                continue
            # Special:FilePath redirects to a thumbnail of the requested width.
            url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + painting["image"].rsplit("/", 1)[-1]
            out.write(json.dumps({
                "id": f"wd-{item}",
                "title": entry["title"],
                "artist": ", ".join(sorted(entry["artists"])),
                "fame": painting["fame"],
                "small": url + "?width=500",
                "hd": url + "?width=1920",
            }, ensure_ascii=False) + "\n")
            count += 1
    return count
