"""Dataset for centered reads from calibrated tissue crops."""

from pathlib import Path
from typing import Callable

import numpy as np
import openslide
import pandas as pd
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .geometry import TileGeometry


class WSI_tiles(Dataset):
    """Read the exact level-zero regions screened by the tissue mask."""

    def __init__(
        self,
        slide_path: str | Path,
        tiles: pd.DataFrame,
        size: tuple[int, int],
        transform: Callable | None = None,
    ) -> None:
        if size[0] != size[1] or size[0] <= 0 or size[0] % 2:
            raise ValueError("Expected an even, positive square tile size")
        self.slide_path = str(slide_path)
        self.slide = None  # Each DataLoader worker opens its own handle.
        xy = tiles[["x", "y"]].to_numpy(dtype=float)
        if not np.isfinite(xy).all() or not np.array_equal(xy, np.rint(xy)):
            raise ValueError("Tile centers must be finite integer coordinates")
        self.xy = xy.astype(np.int64)
        self.transform = transform
        self.size = size
        self.geometry = TileGeometry(size[0])

    def __len__(self) -> int:
        return len(self.xy)

    def __getitem__(self, idx: int) -> Tensor | Image.Image:
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.slide_path)
        x, y = map(int, self.xy[idx])
        origin = self.geometry.origin(x, y, self.slide.dimensions)
        tile = self.slide.read_region(origin, 0, self.size).convert("RGB")
        return self.transform(tile) if self.transform is not None else tile

    def close(self) -> None:
        """Release the OpenSlide handle when iterating in the main process."""
        if self.slide is not None:
            self.slide.close()
            self.slide = None
