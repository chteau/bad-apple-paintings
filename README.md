# Bad Apple!! but it's real paintings

Every frame of *Bad Apple!!* redrawn as a grid of crops from real public-domain paintings: Van Gogh, Monet,
Vermeer, Caravaggio and about 4,300 others. Each crop is chosen so that its light and dark shapes continue
the silhouette in the neighbouring cells.

**Demo:** https://vm.tiktok.com/ZGd49dTWs/

## How it works

1. **Catalogue.** About 8,600 paintings: the open-access collection of the National Gallery of Art
   (Washington, CC0) and every painting on Wikidata that has an article in at least 4 Wikipedia languages
   and whose painter died before 1926. Nudes are excluded, using Wikidata tags and a title filter.
2. **Crops.** Each painting is cut into 4:3 windows at four zoom levels, slid across the whole
   canvas: about 3.9 million crops, each stored as a 32x24 grayscale thumbnail.
3. **Grid size.** For each frame, the coarsest grid (2x2, 4x4, 8x8 or 16x16) whose cells can all be
   matched well. A finer grid, once needed, is held for half a second each side so it doesn't flicker.
4. **Cells.** A brute-force GPU search finds the nearest crops for every cell:
   - a cell keeps its crop while it still fits, so the picture is stable;
   - edge cells take a near-best match, preferring famous paintings;
   - flat black or white cells take the most textured crop of the right tone (skies, fabric, foliage)
     rather than empty canvas;
   - a painting appears at most once per frame.
5. **Render.** Big cells are drawn from high-resolution images and labelled with the artist's name.

## Usage

Needs Python 3.11+, ffmpeg and an NVIDIA GPU with about 8 GB of memory. Data goes in `data/`, videos
in `out/`.

```sh
uv venv && uv pip install -e .
cp /path/to/bad_apple.mp4 data/raw/bad_apple.mp4   # the original video, with its audio

bad-apple-paintings catalog          # painting lists from the NGA and Wikidata
bad-apple-paintings download         # thumbnails (~2 h: Wikimedia is rate-limited)
bad-apple-paintings frames           # decode the video
bad-apple-paintings crops            # cut the paintings into crops (~3 GB)
bad-apple-paintings render           # lay out and render out/grid_0_6572.mp4
bad-apple-paintings download --hd    # large images of the paintings shown in big cells
bad-apple-paintings render           # render again, sharper (the layout is cached)
```

`render --start 900 --end 1200` renders a 10-second excerpt, which is handy for tuning. The settings are
the constants at the top of `bad_apple_paintings/layout.py`.

## Code

| Module | Role |
|---|---|
| `sources/nga.py`, `sources/wikidata.py` | painting catalogues |
| `catalog.py` | merges the catalogues and filters nudes |
| `download.py` | image downloads |
| `frames.py` | video decoding |
| `crops.py` | cuts the paintings into crops |
| `search.py` | nearest-crop search on the GPU |
| `layout.py` | grid size per frame and crop per cell |
| `render.py` | drawing and encoding |

## Credits

*Bad Apple!!* by Alstroemeria Records, an arrangement of a song from Touhou Project by ZUN. Painting images
come from the National Gallery of Art (CC0) and Wikimedia Commons (public domain).

## License

Code under the MIT license, see [LICENSE](LICENSE). The paintings are in the public domain; the music is not
and is not included.
