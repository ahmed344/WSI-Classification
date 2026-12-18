"""Magnification naming and pairing shared by extraction and MIL consumers."""

import hashlib
import json
import re
from pathlib import Path
from typing import Mapping

INPUT_SIZE = 224
EXTRACTION_VERSION = 3
TARGETS = (5, 10, 20, 40, "native")
_TAG = re.compile(r"_(5x|10x|20x|40x|native)$")


def normalize_magnification(value: int | str | None) -> int | str | None:
    """Parse a numerical objective or native resolution. None selects legacy files."""
    if value is None:
        return None
    for target in TARGETS:
        if str(value) == str(target):
            return target
    raise ValueError(f"Unknown magnification {value!r}. Expected 5, 10, 20, 40 or native.")


def scale_tag(value: int | str) -> str:
    """Return a filename token for one explicit extraction target."""
    target = normalize_magnification(value)
    if target is None:
        raise ValueError("An explicit magnification is required for extraction")
    return "native" if target == "native" else f"{target}x"


def window_size(native: int, target: int | str) -> int:
    """Compute an exact level-zero side length and never manufacture detail."""
    target = normalize_magnification(target)
    effective = native if target == "native" else target
    if native not in (20, 40) or effective is None or effective > native:
        raise ValueError(f"Cannot extract {target} from a {native}× slide without upscaling")
    return INPUT_SIZE * native // effective


def _filename_scale(stem: str) -> int | str | None:
    match = _TAG.search(stem)
    return normalize_magnification(match[1].removesuffix("x")) if match else None


def scaled_suffix(suffix: str, magnification: int | str | None) -> str:
    """Select a single feature scale without making it match a legacy glob."""
    if not suffix.endswith(".pt"):
        raise ValueError(f"Feature suffix must end in .pt: {suffix}")
    target = normalize_magnification(magnification)
    stem = suffix[:-3]
    actual = _filename_scale(stem)
    if actual is not None and actual != target:
        raise ValueError(f"Feature suffix {suffix} conflicts with magnification {target}")
    if target is None or actual is not None:
        return suffix
    return f"{stem}_{scale_tag(target)}.pt"


def check_magnification(runtime: Mapping, checkpoint: Mapping) -> None:
    """Refuse an incompatible checkpoint before discovering bags or loading weights."""
    expected = normalize_magnification(runtime.get("magnification"))
    actual = normalize_magnification(checkpoint.get("magnification"))
    if expected != actual:
        raise ValueError(f"Magnification mismatch: config {expected}, checkpoint {actual}. "
                         "Use null for legacy untagged checkpoints.")
    suffix = checkpoint.get("feature_file_suffix")
    if suffix and _filename_scale(str(suffix).removesuffix(".pt")) != actual:
        raise ValueError(f"Checkpoint feature suffix {suffix} conflicts with magnification {actual}")


def digest(path: Path) -> str:
    """Hash file contents in bounded memory, including the row order of CSVs."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_geometry(tiles_path: Path) -> dict | None:
    """Validate a grid's native objective, target, footprint and naming together."""
    metadata = tiles_path.with_suffix(".json")
    target = _filename_scale(tiles_path.stem)
    if not metadata.is_file():
        if target is not None:
            raise ValueError(f"Missing corrected tile metadata: {metadata}")
        return None
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Invalid tile geometry in {metadata}")
    # Version 2 had centered, fixed 20× inputs and untagged coordinate files.
    version = 2 if target is None else EXTRACTION_VERSION
    if (
        record.get("extraction_version") != version
        or record.get("target_magnification") != target
        or record.get("coordinate_convention") != "center"
        or record.get("level") != 0
        or record.get("magnification") not in (20, 40)
        or record.get("tile_size") != window_size(record["magnification"], target or 20)
    ):
        raise ValueError(f"Invalid tile geometry in {metadata}")
    return record


def paired_tiles(feature_path: Path, suffix: str) -> Path:
    """Resolve the matching coordinate grid and reject stale or cross-scale pairs."""
    feature_path = Path(feature_path)
    if not feature_path.name.endswith(suffix):
        raise ValueError(f"Unexpected feature suffix for {feature_path}: {suffix}")
    stem = feature_path.name.removesuffix(suffix)
    target = _filename_scale(suffix.removesuffix(".pt"))
    if target is None:
        return feature_path.with_name(f"{stem}_tiles.csv")
    grid = feature_path.with_name(f"{stem}_tiles_{scale_tag(target)}.csv")
    receipt = feature_path.with_suffix(".json")
    if not grid.is_file() or not receipt.is_file():
        raise ValueError(f"Missing grid or feature metadata for {feature_path}")
    record = read_geometry(grid)
    info = json.loads(receipt.read_text(encoding="utf-8"))
    model = _TAG.sub("", suffix[:-3]).removeprefix("_features_")
    if (
        not isinstance(info, dict)
        or info.get("extraction_version") != EXTRACTION_VERSION
        or info.get("target_magnification") != target
        or info.get("model") != model
        or info.get("grid_sha256") != digest(grid.with_suffix(".json"))
        or record.get("csv_sha256") != digest(grid)
    ):
        raise ValueError(f"Inconsistent magnification, model or grid for {feature_path}")
    if "selection_sha256" in record:
        source = feature_path.with_name(f"{stem}_tiles.csv")
        if not source.is_file() or digest(source) != record["selection_sha256"]:
            raise ValueError(f"Original tile selection changed for {feature_path}")
    return grid
