"""Verify level-zero crop calibration against the original HE-MYO NDPI scans."""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import openslide
import tifffile

from .scales import window_size


_CACHE_VERSION = 1
_MICRONS_PER_UNIT = {"µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 0.001, "mm": 1000.0}


@dataclass(frozen=True)
class Calibration:
    """Verified native spacing, in micrometers per level-zero pixel."""

    magnification: int
    mpp_x: float
    mpp_y: float
    source: str

    def window(self, target: int | str) -> int:
        """Return the native pixel width for the requested effective magnification."""
        return window_size(self.magnification, target)


def _validate_scan(scan: Calibration, name: str) -> None:
    if scan.magnification not in (20, 40):
        raise ValueError(f"{name}: unsupported NDPI magnification {scan.magnification}×")
    # HE-MYO's two scanner calibrations are near 0.46 and 0.23 µm/px.
    expected = 0.46 if scan.magnification == 20 else 0.23
    if not (
        all(abs(value - expected) <= expected * 0.05 for value in (scan.mpp_x, scan.mpp_y))
        and math.isclose(scan.mpp_x, scan.mpp_y, rel_tol=0.01)
    ):
        raise ValueError(
            f"{name}: NDPI spacing ({scan.mpp_x}, {scan.mpp_y}) µm/px "
            f"conflicts with {scan.magnification}× HE-MYO calibration"
        )


def _read_scan(path: Path) -> Calibration:
    try:
        with openslide.OpenSlide(str(path)) as slide:
            props = slide.properties
            power = float(props["openslide.objective-power"])
            x = float(props["openslide.mpp-x"])
            y = float(props["openslide.mpp-y"])
    except (KeyError, TypeError, ValueError, openslide.OpenSlideError) as error:
        raise ValueError(f"{path}: missing or invalid NDPI calibration ({error})") from error
    if not power.is_integer():
        raise ValueError(f"{path}: unsupported NDPI magnification {power}×")
    scan = Calibration(int(power), x, y, "ndpi")
    _validate_scan(scan, str(path))
    return scan


def _check_crop(path: Path, scan: Calibration) -> Calibration:
    with tifffile.TiffFile(path) as image:
        xml = image.ome_metadata
    if not xml:
        return scan
    try:
        pixels = ElementTree.fromstring(xml).find(".//{*}Pixels")
    except ElementTree.ParseError as error:
        raise ValueError(f"{path}: malformed OME metadata") from error
    if pixels is None:
        return scan
    complete = True
    for axis, expected in (("X", scan.mpp_x), ("Y", scan.mpp_y)):
        key = f"PhysicalSize{axis}"
        value = pixels.get(key)
        if value is None:
            complete = False
            continue
        # OME defaults physical pixel size units to micrometers.
        unit = pixels.get(f"{key}Unit", "µm")
        if unit not in _MICRONS_PER_UNIT:
            raise ValueError(f"{path}: unsupported OME {key} unit {unit!r}")
        try:
            mpp = float(value) * _MICRONS_PER_UNIT[unit]
        except ValueError as error:
            raise ValueError(f"{path}: invalid OME {key} {value!r}") from error
        if not math.isclose(mpp, expected, rel_tol=0.005):
            raise ValueError(
                f"{path}: OME {key} {mpp} µm/px conflicts with NDPI {expected} µm/px"
            )
    return replace(scan, source="ome+ndpi") if complete else scan


class CalibrationResolver:
    """Cache verified scan headers per raw root, checking each crop individually."""

    def __init__(
        self, raw_root: Path, cache_path: Path, *, refresh: bool = False, dry_run: bool = False
    ) -> None:
        self.raw_root = Path(raw_root).expanduser().resolve()
        self.cache_path = Path(cache_path)
        self.dry_run = dry_run
        self._index: dict[str, list[Path]] | None = None
        self._scans: dict[str, Calibration] = {}
        self._dirty = False
        if not refresh and self.cache_path.is_file():
            self._load_cache()

    def _load_cache(self) -> None:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data["version"] != _CACHE_VERSION or data["raw_root"] != str(self.raw_root):
                return
            for name, record in data["slides"].items():
                scan = Calibration(**record)
                _validate_scan(scan, name)
                if scan.source != "ndpi":
                    raise ValueError("Expected an NDPI header")
                self._scans[name] = scan
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                f"Invalid calibration cache {self.cache_path}. Refresh it from the original scans."
            ) from error

    def _find_scan(self, name: str) -> Path:
        if self._index is None:
            if not self.raw_root.is_dir():
                raise FileNotFoundError(f"Original scan directory unavailable: {self.raw_root}")
            self._index = {}
            for path in self.raw_root.rglob("*"):
                if path.suffix.lower() == ".ndpi" and path.is_file():
                    self._index.setdefault(path.stem, []).append(path)
        matches = self._index.get(name, [])
        if not matches:
            raise FileNotFoundError(f"No exact NDPI match for {name!r} under {self.raw_root}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous NDPI match for {name!r}: {matches}")
        return matches[0]

    def resolve(self, crop_path: Path) -> Calibration:
        """Validate one crop, falling back to the original for absent pixel sizes."""
        crop = Path(crop_path)
        name = crop.parent.name
        scan = self._scans.get(name)
        if scan is None:
            scan = _read_scan(self._find_scan(name))
        result = _check_crop(crop, scan)
        if name not in self._scans:
            self._scans[name] = scan
            self._dirty = True
        return result

    def save(self) -> None:
        """Persist validated scans atomically unless this is a dry run."""
        if self.dry_run or not self._dirty:
            return
        data = {
            "version": _CACHE_VERSION,
            "raw_root": str(self.raw_root),
            "slides": {name: asdict(scan) for name, scan in self._scans.items()},
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.cache_path.parent, delete=False
        )
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(data, stream, sort_keys=True, indent=2)
            temporary.replace(self.cache_path)
        finally:
            temporary.unlink(missing_ok=True)
        self._dirty = False
