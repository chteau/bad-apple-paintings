"""Cut every painting into millions of candidate crops.

Each crop is a 4:3 window of a painting at one of several zoom levels, slid across the whole painting,
and stored as a GRID_W x GRID_H grayscale vector. Outputs:

- crops.npy: uint8, (N, GRID_H * GRID_W)
- crops_meta.npy: int32, (N, 5) = painting index, x, y, width, height of the crop in the
  thumbnail's pixels (after ``load_trimmed``)
"""
import os
from multiprocessing import Pool

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .catalog import build_index
from .config import CROPS, CROPS_META, GRID_H, GRID_W, PAINTINGS

# Crop heights, as fractions of the largest 4:3 window that fits the painting. Below ~1/3 a crop
# is just a patch of texture and the painting can no longer be recognised.
ZOOMS = (1.0, 0.7, 0.5, 0.35)
STRIDE = 4  # step between neighbouring windows, in grid pixels

# Margin detection: a row or column whose pixels vary less than this is a mat, frame or background.
FLAT_PROFILE = 10
MIN_SIDE = 120  # px: smaller thumbnails are too poor to crop from
MAX_PURE = 0.08  # share of pure white/black pixels above which the image is a cut-out object, not paint
MIN_RANGE = 30  # paintings with less contrast than this (1st..99th percentile) are useless for shapes


def trim_box(gray):
    """(y0, y1, x0, x1) of the painted area: flat margins removed, plus a 3% safety band."""
    def span(profile):
        busy = np.flatnonzero(profile > FLAT_PROFILE)
        if len(busy) == 0:
            return 0, len(profile)
        start, stop = busy[0], busy[-1] + 1
        pad = int((stop - start) * 0.03)
        return start + pad, stop - pad

    gray = gray.astype(np.float32)
    y0, y1 = span(gray.std(axis=1))
    x0, x1 = span(gray.std(axis=0))
    return y0, y1, x0, x1


def load_trimmed(path, flags=cv2.IMREAD_COLOR):
    """Read an image and cut its flat margins off. Returns None if it cannot be read."""
    image = cv2.imread(str(path), flags)
    if image is None:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    y0, y1, x0, x1 = trim_box(gray)
    return image[y0:y1, x0:x1]


def load_gray(path):
    """Trimmed grayscale painting with its contrast stretched, or None if it is unsuitable."""
    image = load_trimmed(path, cv2.IMREAD_GRAYSCALE)
    if image is None or min(image.shape) < MIN_SIDE:
        return None
    if ((image >= 248) | (image <= 4)).mean() > MAX_PURE:
        return None
    lo, hi = np.percentile(image, (1, 99))
    if hi - lo < MIN_RANGE:
        return None
    return np.clip((image.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)


def crops_of(job):
    """All crops of one painting: (vectors, meta), or None if the painting is unsuitable."""
    index, path = job
    image = load_gray(path)
    if image is None:
        return None
    height, width = image.shape
    largest = min(height, width * 3 / 4)
    vectors, meta = [], []
    for zoom in ZOOMS:
        # Shrink the painting so that one crop is exactly GRID_H pixels tall, then slide a window over it.
        factor = GRID_H / (largest * zoom)
        small = cv2.resize(image, (max(GRID_W, round(width * factor)), max(GRID_H, round(height * factor))),
                           interpolation=cv2.INTER_AREA)
        windows = sliding_window_view(small, (GRID_H, GRID_W))[::STRIDE, ::STRIDE]
        rows, cols = windows.shape[:2]
        vectors.append(windows.reshape(rows * cols, GRID_H * GRID_W))

        scale_x, scale_y = width / small.shape[1], height / small.shape[0]
        ys, xs = np.mgrid[0:rows, 0:cols]
        m = np.empty((rows * cols, 5), np.int32)
        m[:, 0] = index
        m[:, 1] = (xs.ravel() * STRIDE * scale_x).round()
        m[:, 2] = (ys.ravel() * STRIDE * scale_y).round()
        m[:, 3] = round(GRID_W * scale_x)
        m[:, 4] = round(GRID_H * scale_y)
        meta.append(m)
    return np.concatenate(vectors), np.concatenate(meta)


def build():
    """Index the paintings, crop them all in parallel, save the crops. Returns (paintings, crops)."""
    items = build_index()
    jobs = [(i, PAINTINGS / f"{item['id']}.jpg") for i, item in enumerate(items)]
    vectors, meta = [], []
    with Pool(os.cpu_count()) as pool:
        for result in pool.imap(crops_of, jobs, chunksize=8):
            if result is not None:
                vectors.append(result[0])
                meta.append(result[1])
    np.save(CROPS, np.concatenate(vectors))
    np.save(CROPS_META, np.concatenate(meta))
    return len(items), sum(len(v) for v in vectors)
