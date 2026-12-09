"""Command line: ``python -m bad_apple_paintings <step>``. Run the steps in the order listed below."""
import argparse
from collections import Counter

import numpy as np

from . import crops, download, frames, render
from .config import CROPS_META, FRAMES, VIDEO
from .sources import nga, wikidata


def main():
    parser = argparse.ArgumentParser(prog="bad-apple-paintings", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("catalog", help="list paintings from the National Gallery of Art and Wikidata")
    get = steps.add_parser("download", help="download painting thumbnails (or, with --hd, large images)")
    get.add_argument("--hd", action="store_true", help="large images of the paintings shown in big cells")
    get.add_argument("sources", nargs="*", help="manifests to use, e.g. nga wd (default: all)")
    video = steps.add_parser("frames", help="decode the video into small grayscale frames")
    video.add_argument("video", nargs="?", default=VIDEO)
    steps.add_parser("crops", help="cut the paintings into crops")
    draw = steps.add_parser("render", help="lay out and render the video")
    draw.add_argument("--start", type=int, default=0, help="first frame")
    draw.add_argument("--end", type=int, help="frame after the last one (default: end of the video)")
    draw.add_argument("--width", type=int, default=1440, help="output width in pixels (4:3)")
    args = parser.parse_args()

    if args.step == "catalog":
        print("National Gallery of Art:", nga.build(), "paintings")
        print("Wikidata:", wikidata.build(), "paintings")
    elif args.step == "download":
        print(dict(download.download_hd() if args.hd else download.download_small(args.sources)))
    elif args.step == "frames":
        print("frames:", frames.extract(args.video))
    elif args.step == "crops":
        paintings, count = crops.build()
        print(f"{count} crops from {paintings} paintings")
    elif args.step == "render":
        end = args.end or len(np.load(FRAMES, mmap_mode="r"))
        path, plan = render.render(args.start, end, args.width)
        painting_of = np.load(CROPS_META)[:, 0]
        used = {painting_of[c] for cells in plan.cells for c in cells}
        print("grids:", dict(sorted(Counter(plan.grids).items())), "| paintings used:", len(used))
        print(path)


if __name__ == "__main__":
    main()
