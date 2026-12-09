"""The painting catalogue: manifests merged, filtered, and frozen into the index the crops refer to."""
import json
import re

from .config import DATA, INDEX, PAINTINGS

# Second line of defence after the Wikidata tags: titles that usually mean a nude, in French and English.
# Deliberately broad (it also drops innocent "Diane" or "Paris" paintings): missing a few is fine.
NUDE_TITLE = re.compile(
    r"\b(nus?|nues?|nudes?|naked|nudit\w*|v[eé]nus|baigneu\w*|bathers?|bathing|bath|bain|odalis\w*|"
    r"susann?[ae]|suzanne|l[eé]da|dana[eë]|toilette?|androm\w*|[eè]ve|adam|gr[aâ]ces?|p[aâ]ris|lucr[eè]\w*|"
    r"cl[eé]op[aâ]tr\w*|nymph\w*|bath?sh?eba|bethsab\w*|olympia|maja|diane?|galat[eé]\w*|naissance|birth|"
    r"dormeuse|sleeping|ariadne|ariane|psych[eé]|cupid\w*|amour|bacchan\w*|sabines?|satyr\w*|pan)\b",
    re.IGNORECASE,
)


def load_manifests(sources=None):
    """All manifest entries, from the given sources (e.g. ["nga", "wd"]) or from every manifest found."""
    paths = [DATA / f"manifest_{s}.jsonl" for s in sources] if sources else sorted(DATA.glob("manifest_*.jsonl"))
    items = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            items.extend(json.loads(line) for line in f)
    return items


def build_index():
    """Keep downloaded, non-nude paintings and save them to paintings_index.json.

    Crops refer to paintings by their position in this list, so it is written once, when crops are built.
    """
    items = [item for item in load_manifests()
             if (PAINTINGS / f"{item['id']}.jpg").exists() and not NUDE_TITLE.search(item["title"])]
    INDEX.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def load_index():
    return json.loads(INDEX.read_text(encoding="utf-8"))
