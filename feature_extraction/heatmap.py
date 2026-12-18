"""Use the same level-zero image frame for tissue previews and tile maps."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from PIL import Image
from tqdm import tqdm

try:
    import openslide
except ImportError:  # Pillow can still read ordinary image files.
    openslide = None


def _load_preview(
    image_path: Path | None, thumbnail_size: int,
) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    if image_path is None:
        return None, None
    if thumbnail_size <= 0:
        raise ValueError("thumbnail_size must be positive.")
    target = (thumbnail_size, thumbnail_size)
    dimensions = None
    if openslide is not None:
        try:
            with openslide.OpenSlide(str(image_path)) as slide:
                dimensions = slide.dimensions
                return np.asarray(slide.get_thumbnail(target).convert("RGB")), dimensions
        except Exception:
            pass
    try:
        with Image.open(image_path) as image:
            dimensions = image.size
            image.thumbnail(target)
            return np.asarray(image.convert("RGB")), dimensions
    except Exception as error:
        tqdm.write(f"Warning: Could not load thumbnail '{image_path}': {error}")
        return None, dimensions


def load_tissue_thumbnail(image_path: Path | None, thumbnail_size: int) -> np.ndarray | None:
    """Return the RGB preview alone for callers of the original thumbnail API."""
    return _load_preview(image_path, thumbnail_size)[0]


def draw_tissue_thumbnail(
    axis: Axes, image_path: Path | None, thumbnail_size: int,
) -> tuple[int, int] | None:
    """Draw the preview and return the native width and height for all map panels."""
    preview, dimensions = _load_preview(image_path, thumbnail_size)
    if preview is None or dimensions is None:
        axis.text(0.5, 0.5, "Thumbnail\nNot Available", ha="center", va="center")
    else:
        width, height = dimensions
        axis.imshow(preview, origin="upper", extent=(0, width, height, 0))
    axis.axis("off")
    return dimensions


def configure_spatial_axis(
    axis: Axes, coordinates: np.ndarray, tile_size: int, dimensions: tuple[int, int] | None = None,
) -> None:
    """Keep offsets visible in the full tissue frame, falling back to tile bounds."""
    if dimensions is None:
        left, top = coordinates.min(axis=0) - tile_size / 2
        right, bottom = coordinates.max(axis=0) + tile_size / 2
    else:
        left = top = 0
        right, bottom = dimensions
    axis.set_xlim(left, right)
    axis.set_ylim(bottom, top)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
