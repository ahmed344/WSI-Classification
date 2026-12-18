"""Level-zero tile geometry shared by extraction and visualization."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scales import read_geometry


@dataclass(frozen=True)
class TileGeometry:
    """The footprint of a tile in level-zero pixels."""

    tile_size: int
    legacy_offset: bool = False

    def centers(self, coordinates: np.ndarray) -> np.ndarray:
        """Convert historical top-left reads for display only, preserving CSV order."""
        if self.legacy_offset:
            return coordinates + self.tile_size / 2
        return coordinates

    def origin(self, x: int, y: int, dimensions: tuple[int, int]) -> tuple[int, int]:
        """Get the upper-left corner of a complete, centered, level-zero window."""
        half = self.tile_size // 2
        left, top = x - half, y - half
        width, height = dimensions
        if left < 0 or top < 0 or left + self.tile_size > width or top + self.tile_size > height:
            raise ValueError(f"Tile at ({x}, {y}) extends outside {dimensions}")
        return left, top


def resolve_geometry(
    tiles_path: str | Path | None,
    tile_size: int = 448,
    legacy_offset: bool = False,
) -> TileGeometry:
    """Read the crop's actual footprint, using configured sizes for old datasets only."""
    record = read_geometry(Path(tiles_path)) if tiles_path else None
    if record is not None:
        if legacy_offset:
            raise ValueError(f"Cannot apply a legacy tile offset to corrected tiles: {tiles_path}")
        return TileGeometry(int(record["tile_size"]))
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    return TileGeometry(tile_size, legacy_offset)
