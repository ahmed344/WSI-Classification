"""Publish and validate calibrated grids and row-aligned feature tensors."""

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator

import openslide
import pandas as pd
import torch

from .calibration import Calibration
from .geometry import EXTRACTION_VERSION, INPUT_SIZE
from .utils import HSV_LOWER, HSV_UPPER, QUANTILE, create_tiles, tile_overlay


FEATURE_DIMS = {"hoptimus": 1536, "uni2h": 1536, "genbio": 4608}


@contextmanager
def _publish(path: Path) -> Iterator[Path]:
    """Move a finished file into place only after all writes succeed."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _write_json(path: Path, record: dict) -> None:
    with _publish(path) as temp:
        temp.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


@dataclass
class Crop:
    """Source image and one verified grid shared by all feature models."""

    link: Path
    tiles: pd.DataFrame
    tile_size: int
    grid_hash: str

    def feature_path(self, model: str) -> Path:
        """Keep the original loader's suffix and naming convention."""
        stem = self.link.name.removesuffix(".ome.tiff")
        return self.link.with_name(f"{stem}_features_{model}.pt")

    def _check_tensor(self, model: str, tensor: torch.Tensor) -> None:
        expected = (len(self.tiles), FEATURE_DIMS[model])
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected:
            raise ValueError(f"{self.feature_path(model)}: expected feature shape {expected}")

    def _feature_record(self, model: str, tensor_path: Path) -> dict:
        return {
            "extraction_version": EXTRACTION_VERSION,
            "model": model,
            "grid_sha256": self.grid_hash,
            "tensor_sha256": _digest(tensor_path),
        }

    def has_features(self, model: str) -> bool:
        """Check size, order, model and file integrity before skipping inference."""
        path = self.feature_path(model)
        if not path.exists():
            return False
        receipt = path.with_suffix(".json")
        if not receipt.is_file() or path.is_symlink():
            raise ValueError(f"Unverified legacy or incomplete tensor: {path}")
        if json.loads(receipt.read_text()) != self._feature_record(model, path):
            raise ValueError(f"Stale or changed feature tensor: {path}")
        self._check_tensor(model, torch.load(path, weights_only=True, map_location="meta"))
        return True

    def save_features(self, model: str, tensor: torch.Tensor) -> None:
        """Publish the tensor last, so interrupted runs never expose partial bags."""
        self._check_tensor(model, tensor)
        path = self.feature_path(model)
        with _publish(path) as temp:
            torch.save(tensor, temp)
            _write_json(path.with_suffix(".json"), self._feature_record(model, temp))


def _grid_record(source: Path, calibration: Calibration, dimensions: tuple[int, int]) -> dict:
    stat = source.stat()
    return {
        **asdict(calibration),
        "extraction_version": EXTRACTION_VERSION,
        "coordinate_convention": "center",
        "level": 0,
        "tile_size": calibration.tile_size,
        "model_input_size": INPUT_SIZE,
        "dimensions": list(dimensions),
        "source_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "hsv_lower": list(HSV_LOWER),
        "hsv_upper": list(HSV_UPPER),
        "quantile": QUANTILE,
    }


def _read_grid(csv_path: Path, metadata: dict) -> pd.DataFrame:
    if csv_path.is_symlink() or _digest(csv_path) != metadata["csv_sha256"]:
        raise ValueError(f"Changed tile CSV or row order: {csv_path}")
    tiles = pd.read_csv(csv_path)
    if list(tiles.columns) != ["id", "x", "y"] or len(tiles) != metadata["tile_count"]:
        raise ValueError(f"Invalid coordinate columns or row count: {csv_path}")
    width, height = metadata["dimensions"]
    side = metadata["tile_size"]
    half = side // 2
    x, y = tiles.x, tiles.y
    if (
        tiles.empty or not tiles.id.equals(pd.Series(range(len(tiles))))
        or not ((x % side == half) & (y % side == half)).all()
        or not (x.between(half, width - half) & y.between(half, height - half)).all()
        or not (y * width + x).diff().iloc[1:].gt(0).all()
    ):
        raise ValueError(f"Invalid center grid or order: {csv_path}")
    return tiles


def prepare_crop(
    source: Path, relative: Path, output_root: Path, qc_root: Path, calibration: Calibration
) -> Crop:
    """Create or verify an isolated, reusable tile dataset for one crop."""
    link = output_root / relative
    stem = source.name.removesuffix(".ome.tiff")
    csv_path = link.with_name(f"{stem}_tiles.csv")
    metadata_path = csv_path.with_suffix(".json")
    qc = (qc_root / relative).with_name(f"{stem}_tiles_overlay.png")
    for folder, root in ((link.parent, output_root), (qc.parent, qc_root)):
        if not folder.resolve().is_relative_to(root.resolve()) or folder.resolve() != folder:
            raise ValueError(f"Unexpected symlink in output directory: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != source.resolve():
            raise ValueError(f"Wrong crop symlink: {link}")
    elif link.exists():
        raise ValueError(f"Refusing to overwrite an existing image: {link}")
    else:
        link.symlink_to(os.path.relpath(source, link.parent))

    with openslide.OpenSlide(str(source)) as slide:
        record = _grid_record(source, calibration, slide.dimensions)
        if metadata_path.exists():
            stored = json.loads(metadata_path.read_text())
            if any(stored.get(k) != v for k, v in record.items()):
                raise ValueError(f"Stale tile geometry or source: {metadata_path}")
        elif csv_path.exists() or any(
            link.with_name(f"{stem}_features_{name}.pt").exists() for name in FEATURE_DIMS
        ):
            raise ValueError(f"Unverified legacy outputs alongside {link}")
        if not csv_path.exists():
            tiles = create_tiles(slide, calibration.tile_size)
            if tiles.empty:
                raise ValueError(f"No complete tissue tiles found for {source}")
            with _publish(csv_path) as temp:
                tiles.to_csv(temp, index=False)
                record.update(tile_count=len(tiles), csv_sha256=_digest(temp))
                if metadata_path.exists() and stored != record:
                    raise ValueError(f"Cannot reconstruct original grid: {metadata_path}")
                _write_json(metadata_path, record)
        else:
            record = stored
        tiles = _read_grid(csv_path, record)

    if not qc.is_file() or qc.stat().st_mtime_ns < csv_path.stat().st_mtime_ns:
        preview = tile_overlay(link, tiles, calibration.tile_size)
        with _publish(qc) as temp:
            preview.save(temp, format="PNG")
    return Crop(link, tiles, calibration.tile_size, _digest(metadata_path))
