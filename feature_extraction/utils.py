"""Derive encoder windows from the original selected 448-pixel regions."""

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
SELECTION_SIZE = 448


def read_selection(path: Path, dimensions: tuple[int, int]) -> pd.DataFrame:
    """Validate original tile centers, retaining CSV order and partial edge parents."""
    data = pd.read_csv(path)
    if data.columns[0] == "Unnamed: 0":
        data = data.iloc[:, 1:]
    if list(data.columns) != ["id", "x", "y"] or not isinstance(data.index, pd.RangeIndex):
        raise ValueError(f"{path}: expected selection columns id,x,y")
    try:
        values = data.to_numpy(dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{path}: expected numeric tile IDs and centers") from exc
    if not np.isfinite(values).all() or not np.array_equal(values, np.rint(values)):
        raise ValueError(f"{path}: expected finite integer tile IDs and centers")
    if (values[:, 0] < 0).any() or data.id.duplicated().any():
        raise ValueError(f"{path}: expected unique nonnegative tile IDs")
    xy = values[:, 1:]
    if (xy < 0).any() or (xy >= dimensions).any():
        raise ValueError(f"{path}: selection center outside crop dimensions {dimensions}")
    if not (xy % SELECTION_SIZE == SELECTION_SIZE // 2).all():
        raise ValueError(f"{path}: expected centers on the original 448-pixel grid")
    if data.duplicated(["x", "y"]).any():
        raise ValueError(f"{path}: duplicate selection centers")
    return data.astype(np.int64)


def _subdivide(
    origins: np.ndarray, dimensions: tuple[int, int], slide: openslide.OpenSlide | None
) -> np.ndarray:
    """Test each complete child separately, reading at most one patch per parent."""
    width, height = dimensions
    side = SELECTION_SIZE // 2
    children = []
    for left, top in origins.tolist():
        cols = min(2, (width - left) // side)
        rows = min(2, (height - top) // side)
        if cols < 1 or rows < 1:
            continue
        counts = None
        if slide is not None:
            region = slide.read_region((left, top), 0, (cols * side, rows * side))
            hsv = cv2.cvtColor(np.asarray(region.convert("RGB")), cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
            counts = np.count_nonzero(mask.reshape(rows, side, cols, side), axis=(1, 3))
        for row in range(rows):
            for col in range(cols):
                # Binary mask: quantile(.75) > 0 requires at least 25% positive pixels.
                if counts is None or counts[row, col] >= side * side * (1 - QUANTILE):
                    children.append((left + col * side, top + row * side))
    children.sort(key=lambda point: (point[1], point[0]))
    return np.asarray(children, dtype=np.int64).reshape(-1, 2)


def _merge(
    origins: np.ndarray, dimensions: tuple[int, int], factor: int
) -> np.ndarray:
    """Choose one grid phase maximizing complete, nonoverlapping blocks."""
    width, height = dimensions
    rows, cols = height // SELECTION_SIZE, width // SELECTION_SIZE
    if min(rows, cols) < factor or len(origins) < factor * factor:
        return np.empty((0, 2), dtype=np.int64)
    occupied = np.zeros((rows, cols), dtype=bool)
    x, y = (origins // SELECTION_SIZE).T
    occupied[y, x] = True
    regions = np.lib.stride_tricks.sliding_window_view(occupied, (factor, factor))
    top, left = np.nonzero(regions.all(axis=(2, 3)))
    if not len(top):
        return np.empty((0, 2), dtype=np.int64)
    # Starts with the same phase cannot overlap. argmax breaks ties top then left.
    phase = (top % factor) * factor + left % factor
    keep = phase == np.bincount(phase).argmax()
    return np.column_stack((left[keep], top[keep])) * SELECTION_SIZE


def derive_tiles(
    selection: pd.DataFrame,
    dimensions: tuple[int, int],
    tile_size: int,
    slide: openslide.OpenSlide | None = None,
) -> pd.DataFrame:
    """Derive full windows from validated selections. Without a slide, count all children."""
    if tile_size not in (224, 448, 896, 1792):
        raise ValueError(f"Unsupported tile size: {tile_size}")
    origins = selection[["x", "y"]].to_numpy(dtype=np.int64) - SELECTION_SIZE // 2
    if tile_size < SELECTION_SIZE:
        origins = _subdivide(origins, dimensions, slide)
    else:
        origins = origins[(origins + SELECTION_SIZE <= dimensions).all(axis=1)]
        if tile_size > SELECTION_SIZE:
            origins = _merge(origins, dimensions, tile_size // SELECTION_SIZE)
    tiles = pd.DataFrame(origins + tile_size // 2, columns=["x", "y"])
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
