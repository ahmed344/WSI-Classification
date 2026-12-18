"""Level-zero tile geometry shared by extraction and visualization."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


EXTRACTION_VERSION = 2
INPUT_SIZE = 224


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
    metadata = Path(tiles_path).with_suffix(".json") if tiles_path else None
    if metadata is not None and metadata.is_file():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or record.get("extraction_version") != EXTRACTION_VERSION
            or record.get("level") != 0
            or record.get("coordinate_convention") != "center"
            or record.get("magnification") not in (20, 40)
            or record.get("tile_size") != INPUT_SIZE * (record["magnification"] // 20)
        ):
            raise ValueError(f"Invalid tile geometry in {metadata}")
        if legacy_offset:
            raise ValueError(f"Cannot apply a legacy tile offset to corrected tiles: {metadata}")
        return TileGeometry(int(record["tile_size"]))
    if metadata is not None and len(metadata.parents) >= 3:
        root = metadata.parents[2]
        if root.name == "Processed_v2" or (root / ".extraction_v2").exists():
            raise ValueError(f"Missing corrected tile metadata: {metadata}")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    return TileGeometry(tile_size, legacy_offset)
