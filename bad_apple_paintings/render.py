"""Draw the planned frames from the paintings and encode them with the song."""
import functools
import json
import subprocess

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import layout
from .catalog import load_index
from .config import CROPS, CROPS_META, DATA, FPS, FRAMES, HD_NEEDED, OUT, PAINTINGS, PAINTINGS_HD, VIDEO
from .crops import load_trimmed
from .search import CropIndex

HD_MAX_GRID = 4  # cells of grids this coarse are big enough to need the HD images
LABEL_MAX_GRID = 4  # artist names are only readable on cells this big


def make_plan(start, end):
    """The layout of frames [start, end), computed once and cached in data/."""
    path = DATA / f"plan_{start}_{end}.npz"
    if path.exists():
        return layout.Plan.load(path)
    frames = layout.soften(np.load(FRAMES)[start:end])
    crops = np.load(CROPS, mmap_mode="r")
    painting_of = np.load(CROPS_META)[:, 0]
    fame = np.log1p([item["fame"] for item in load_index()])
    plan = layout.plan(frames, CropIndex(crops, painting_of), crops, fame)
    torch.cuda.empty_cache()
    plan.save(path)
    return plan


class Painter:
    """Cuts crops out of the painting images, at the best resolution available."""

    def __init__(self, items, meta):
        self.items, self.meta = items, meta

    @functools.lru_cache(maxsize=3000)
    def small(self, painting):
        return load_trimmed(PAINTINGS / f"{self.items[painting]['id']}.jpg")

    @functools.lru_cache(maxsize=200)
    def hd(self, painting):
        path = PAINTINGS_HD / f"{self.items[painting]['id']}.jpg"
        return load_trimmed(path) if path.exists() else None

    def cell(self, crop, width, height, hd=False):
        """Crop ``crop`` resized to width x height (BGR)."""
        painting, x, y, w, h = (int(v) for v in self.meta[crop])
        image = self.small(painting)
        large = self.hd(painting) if hd else None
        if large is not None:  # crop coordinates are in thumbnail pixels: scale them to the HD image
            sx, sy = large.shape[1] / image.shape[1], large.shape[0] / image.shape[0]
            image, x, y, w, h = large, round(x * sx), round(y * sy), round(w * sx), round(h * sy)
        piece = np.ascontiguousarray(image[y:y + h, x:x + w])
        interpolation = cv2.INTER_AREA if piece.shape[1] > width else cv2.INTER_CUBIC
        return cv2.resize(piece, (width, height), interpolation=interpolation)


def draw_frame(painter, items, n, cells, width, height, font):
    """One RGB frame: an n x n grid of crops separated by black lines, labelled with artists if big."""
    cw, ch = width // n, height // n
    canvas = np.zeros((height, width, 3), np.uint8)
    for j, crop in enumerate(cells):
        row, col = divmod(j, n)
        canvas[row * ch:(row + 1) * ch, col * cw:(col + 1) * cw] = \
            painter.cell(int(crop), cw, ch, hd=n <= HD_MAX_GRID)[..., ::-1]
    canvas[::ch][:n] = 0
    canvas[:, ::cw][:, :n] = 0
    image = Image.fromarray(canvas)
    if n <= LABEL_MAX_GRID:
        draw = ImageDraw.Draw(image)
        for j, crop in enumerate(cells):
            row, col = divmod(j, n)
            artist = items[painter.meta[crop, 0]]["artist"] or "?"
            draw.text((col * cw + 6, row * ch + 4), artist, font=font, fill="white", stroke_width=2, stroke_fill="black")
    return image


def encoder(path, width, height, start, end):
    """An ffmpeg process that takes raw RGB frames on stdin and muxes them with the song."""
    return subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
         "-ss", f"{start / FPS}", "-t", f"{(end - start) / FPS}", "-i", str(VIDEO),
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        stdin=subprocess.PIPE,
    )


def render(start, end, width=1440):
    """Render frames [start, end) to out/grid_<start>_<end>.mp4 and return (path, plan).

    Also writes data/hd_needed.json, the paintings shown in big cells, for ``download --hd``.
    """
    plan = make_plan(start, end)
    items, meta = load_index(), np.load(CROPS_META)
    big = {items[meta[c, 0]]["id"] for n, cells in zip(plan.grids, plan.cells) if n <= HD_MAX_GRID for c in cells}
    HD_NEEDED.write_text(json.dumps(sorted(big)))

    height = width * 3 // 4
    painter = Painter(items, meta)
    font = ImageFont.truetype("DejaVuSans.ttf", max(11, width // 110))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"grid_{start}_{end}.mp4"
    ffmpeg = encoder(path, width, height, start, end)
    for n, cells in zip(plan.grids, plan.cells):
        ffmpeg.stdin.write(draw_frame(painter, items, n, cells, width, height, font).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    return path, plan
