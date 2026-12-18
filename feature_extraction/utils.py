"""Screen full tiles and draw the windows actually used by the encoders."""

from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
from PIL import Image, ImageDraw

from .geometry import TileGeometry


HSV_LOWER = (0, 10, 0)
HSV_UPPER = (180, 255, 220)
QUANTILE = 0.75


def create_tiles(slide: openslide.OpenSlide, tile_size: int) -> pd.DataFrame:
    """Screen disjoint level-zero windows in row-major order, without edge padding."""
    width, height = slide.dimensions
    side = tile_size
    columns = width // side
    # Limit peak RAM even on very large crops. Never split a tile across strips.
    chunk = max(1, 8192 // side)
    coords = []
    for row in range(height // side):
        top = row * side
        for start in range(0, columns, chunk):
            count = min(columns - start, chunk)
            strip = slide.read_region((start * side, top), 0, (count * side, side))
            hsv = cv2.cvtColor(np.asarray(strip.convert("RGB")), cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
            pixels = np.count_nonzero(mask.reshape(side, count, side), axis=(0, 2))
            # For this binary mask, quantile(mask, .75) > 0 iff at least 1/4
            # of the pixels pass. Both supported window areas are divisible by 4.
            keep = pixels >= side * side * (1 - QUANTILE)
            for column in np.flatnonzero(keep):
                coords.append(((start + int(column)) * side + side // 2, top + side // 2))
    tiles = pd.DataFrame(coords, columns=["x", "y"])
    tiles.insert(0, "id", range(len(tiles)))
    return tiles


def tile_overlay(
    slide_path: Path, tiles: pd.DataFrame, tile_size: int, max_side: int = 1600
) -> Image.Image:
    """Draw the complete extraction footprints on a scaled, unlabeled preview."""
    with openslide.OpenSlide(str(slide_path)) as slide:
        width, height = slide.dimensions
        preview = slide.get_thumbnail((max_side, max_side)).convert("RGB")
    sx, sy = preview.width / width, preview.height / height
    geometry = TileGeometry(tile_size)
    draw = ImageDraw.Draw(preview)
    for x, y in tiles[["x", "y"]].itertuples(index=False, name=None):
        left, top = geometry.origin(x, y, (width, height))
        draw.rectangle(
            (round(left * sx), round(top * sy),
             round((left + tile_size) * sx) - 1, round((top + tile_size) * sy) - 1),
            outline=(0, 142, 131),
            width=1,
        )
    return preview
