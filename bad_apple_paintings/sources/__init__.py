"""Painting catalogues. Each source writes data/manifest_<name>.jsonl, one painting per line:

    {"id", "title", "artist", "fame", "small": image URL (~500 px), "hd": image URL (large)}

``fame`` is the number of Wikipedia language editions with an article on the painting (0 when unknown).
"""
