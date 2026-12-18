"""Publish and validate calibrated grids and row-aligned feature tensors."""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator

import openslide
import pandas as pd
import torch

from .calibration import Calibration
from .scales import EXTRACTION_VERSION, INPUT_SIZE, digest, scale_tag, scaled_suffix
from .utils import HSV_LOWER, HSV_UPPER, QUANTILE, derive_tiles, read_selection, tile_overlay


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


@dataclass
class Crop:
    """Source image and one verified grid shared by all feature models."""

    source: Path
    target: int | str
    tiles: pd.DataFrame
    tile_size: int
    grid_hash: str

    def feature_path(self, model: str) -> Path:
        """Keep encoder and scale distinct in the source crop's own folder."""
        stem = self.source.name.removesuffix(".ome.tiff")
        suffix = scaled_suffix(f"_features_{model}.pt", self.target)
        return self.source.with_name(stem + suffix)

    def _check_tensor(self, model: str, tensor: torch.Tensor) -> None:
        expected = (len(self.tiles), FEATURE_DIMS[model])
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected:
            raise ValueError(f"{self.feature_path(model)}: expected feature shape {expected}")

    def _feature_record(self, model: str, tensor_path: Path) -> dict:
        return {
            "extraction_version": EXTRACTION_VERSION,
            "model": model,
            "target_magnification": self.target,
            "grid_sha256": self.grid_hash,
            "tensor_sha256": digest(tensor_path),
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


@dataclass(frozen=True)
class GridSpec:
    """Identify a crop, its immutable selection and one requested output scale."""

    source: Path
    calibration: Calibration
    target: int | str

    @property
    def side(self) -> int:
        """Native read window for this slide and target."""
        return self.calibration.window(self.target)

    def path(self, suffix: str) -> Path:
        """Resolve a sibling file without changing the original tissue name."""
        return self.source.with_name(self.source.name.removesuffix(".ome.tiff") + suffix)

    @property
    def selection(self) -> Path:
        """Existing user-selected 448-pixel regions."""
        return self.path("_tiles.csv")

    @property
    def grid(self) -> Path:
        """Shared coordinate file for the selected magnification."""
        return self.path(f"_tiles_{scale_tag(self.target)}.csv")

    def record(self, dimensions: tuple[int, int]) -> dict:
        """Bind cached grids to the crop, selection, scale and filtering policy."""
        stat = self.source.stat()
        return {
            **asdict(self.calibration),
            "extraction_version": EXTRACTION_VERSION,
            "coordinate_convention": "center",
            "level": 0,
            "target_magnification": self.target,
            "effective_magnification": self.calibration.magnification * INPUT_SIZE // self.side,
            "tile_size": self.side,
            "model_input_size": INPUT_SIZE,
            "dimensions": list(dimensions),
            "source_bytes": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "selection_sha256": digest(self.selection),
            "hsv_lower": list(HSV_LOWER),
            "hsv_upper": list(HSV_UPPER),
            "quantile": QUANTILE,
        }


def _read_grid(path: Path, record: dict, candidates: pd.DataFrame) -> pd.DataFrame:
    """Require the stored grid to match all candidates or their filtered subsequence."""
    if path.is_symlink() or digest(path) != record.get("csv_sha256"):
        raise ValueError(f"Changed tile CSV or row order: {path}")
    tiles = pd.read_csv(path)
    if list(tiles.columns) != ["id", "x", "y"] or len(tiles) != record.get("tile_count"):
        raise ValueError(f"Invalid coordinate columns or row count: {path}")
    if record["tile_size"] == INPUT_SIZE:
        # Only subdivided 224-pixel children have an additional tissue filter.
        allowed = pd.MultiIndex.from_frame(candidates[["x", "y"]])
        actual = pd.MultiIndex.from_frame(tiles[["x", "y"]])
        candidates = candidates.loc[allowed.isin(actual)].reset_index(drop=True)
        candidates["id"] = range(len(candidates))
    if tiles.empty or not tiles.equals(candidates):
        raise ValueError(f"Invalid center grid or order: {path}")
    return tiles


def prepare_crop(spec: GridSpec, qc_root: Path, *, dry_run: bool = False) -> Crop:
    """Prepare a verified shared grid in place. Dry runs count unfiltered children."""
    csv_path = spec.grid
    metadata = csv_path.with_suffix(".json")
    tag = scale_tag(spec.target)
    if not spec.selection.is_file():
        raise FileNotFoundError(f"Missing original tile selection: {spec.selection}")
    with openslide.OpenSlide(str(spec.source)) as slide:
        dimensions = slide.dimensions
        record = spec.record(dimensions)
        selection = read_selection(spec.selection, dimensions)
        stored = None
        if metadata.is_file():
            stored = json.loads(metadata.read_text())
            if not isinstance(stored, dict) or any(stored.get(k) != v for k, v in record.items()):
                raise ValueError(f"Stale tile geometry, original selection or source: {metadata}")
        elif csv_path.exists() or any(
            spec.path(scaled_suffix(f"_features_{model}.pt", spec.target)).exists()
            for model in FEATURE_DIMS
        ):
            raise ValueError(f"Unverified scale-specific outputs for {csv_path}")
        if csv_path.is_file():
            candidates = derive_tiles(selection, dimensions, spec.side)
            tiles = _read_grid(csv_path, stored, candidates)
        else:
            tiles = derive_tiles(selection, dimensions, spec.side, None if dry_run else slide)
            if dry_run or tiles.empty:
                if tiles.empty and stored is not None:
                    raise ValueError(f"Cannot reconstruct original grid: {metadata}")
                return Crop(spec.source, spec.target, tiles, spec.side, "")
            with _publish(csv_path) as temp:
                tiles.to_csv(temp, index=False)
                record.update(tile_count=len(tiles), csv_sha256=digest(temp))
                if stored is not None and stored != record:
                    raise ValueError(f"Cannot reconstruct original grid: {metadata}")
                _write_json(metadata, record)

    if not dry_run:
        relative = Path(*spec.source.parts[-3:])
        qc = (qc_root / tag / relative).with_name(
            spec.source.name.removesuffix(".ome.tiff") + "_tiles_overlay.png"
        )
        if not qc.parent.resolve().is_relative_to(qc_root.resolve()):
            raise ValueError(f"Unexpected symlink in QC path: {qc}")
        if not qc.is_file() or qc.stat().st_mtime_ns < csv_path.stat().st_mtime_ns:
            qc.parent.mkdir(parents=True, exist_ok=True)
            preview = tile_overlay(spec.source, tiles, spec.side)
            with _publish(qc) as temp:
                preview.save(temp, format="PNG")
    return Crop(spec.source, spec.target, tiles, spec.side, digest(metadata))
