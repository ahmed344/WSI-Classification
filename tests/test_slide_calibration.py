"""Verify the NDPI header cache and independent OME crop checks."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from feature_extraction import calibration
from feature_extraction.calibration import Calibration, CalibrationResolver


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw = tmp_path / "Raw"
    original = raw / "Scans" / "Example slide .NDPI"
    original.parent.mkdir(parents=True)
    original.touch()
    crop = tmp_path / "Processed" / "Healthy" / original.stem / "0_0.ome.tiff"
    crop.parent.mkdir(parents=True)
    return raw, tmp_path / "output" / "calibration.json", crop


@pytest.fixture
def scan(monkeypatch: pytest.MonkeyPatch) -> Mock:
    properties = {
        "openslide.objective-power": "40",
        "openslide.mpp-x": "0.229848",
        "openslide.mpp-y": "0.229864",
    }
    reader = Mock(return_value=nullcontext(SimpleNamespace(properties=properties)))
    monkeypatch.setattr(calibration.openslide, "OpenSlide", reader)
    return reader


def _crop(path: Path, **metadata: str | float) -> None:
    tifffile.imwrite(path, np.zeros((16, 16), dtype=np.uint8), ome=bool(metadata),
                     metadata=metadata or None)


def test_read_native_20x_and_convert_ome_units(paths, scan) -> None:
    raw, cache, crop = paths
    scan.return_value.enter_result.properties.update({
        "openslide.objective-power": "20.0",
        "openslide.mpp-x": "0.459707",
        "openslide.mpp-y": "0.459728",
    })
    _crop(crop, PhysicalSizeX=460, PhysicalSizeXUnit="nm",
          PhysicalSizeY=0.46, PhysicalSizeYUnit="µm")
    resolver = CalibrationResolver(raw, cache, dry_run=True)
    result = resolver.resolve(crop)
    assert result == Calibration(20, 0.459707, 0.459728, "ome+ndpi")
    assert result.window(20) == 224
    resolver.save()
    assert not cache.parent.exists()
    scan.assert_called_once_with(str(raw / "Scans" / "Example slide .NDPI"))


def test_40x_scan_used_for_missing_crop_metadata_and_reused_offline(paths, scan) -> None:
    raw, cache, crop = paths
    resolver = CalibrationResolver(raw, cache)
    _crop(crop)
    result = resolver.resolve(crop)
    assert result == Calibration(40, 0.229848, 0.229864, "ndpi")
    assert result.window(20) == 448
    second = crop.with_name("10_10.ome.tiff")
    _crop(second, PhysicalSizeX=0.23, PhysicalSizeY=0.23)
    assert resolver.resolve(second).source == "ome+ndpi"
    scan.assert_called_once()
    resolver.save()
    assert cache.is_file()
    raw.rename(raw.with_name("disconnected"))
    offline = CalibrationResolver(raw, cache)
    assert offline.resolve(crop) == result
    _crop(second, PhysicalSizeX=0.23, PhysicalSizeY=0.46)
    with pytest.raises(ValueError, match="PhysicalSizeY.*conflicts"):
        offline.resolve(second)
    scan.assert_called_once()
    with pytest.raises(FileNotFoundError, match="unavailable"):
        CalibrationResolver(raw, cache, refresh=True).resolve(crop)
    with pytest.raises(FileNotFoundError, match="unavailable"):
        CalibrationResolver(raw / "other", cache).resolve(crop)


def test_missing_axis_falls_back_but_still_compares_available_axis(paths, scan) -> None:
    raw, cache, crop = paths
    resolver = CalibrationResolver(raw, cache)
    _crop(crop, PhysicalSizeX=0.23)
    assert resolver.resolve(crop).source == "ndpi"
    _crop(crop, PhysicalSizeY=0.46)
    with pytest.raises(ValueError, match="PhysicalSizeY.*conflicts"):
        resolver.resolve(crop)


def test_reject_ambiguous_stems_and_inexact_matches(paths, scan) -> None:
    raw, cache, crop = paths
    duplicate = raw / "Example slide .ndpi"
    duplicate.touch()
    with pytest.raises(ValueError, match="Ambiguous NDPI"):
        CalibrationResolver(raw, cache).resolve(crop)
    inexact = crop.parent.with_name("Example slide") / crop.name
    with pytest.raises(FileNotFoundError, match="No exact NDPI"):
        CalibrationResolver(raw, cache).resolve(inexact)
    scan.assert_not_called()


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("openslide.objective-power", "10", "unsupported NDPI magnification"),
        ("openslide.objective-power", "40.2", "unsupported NDPI magnification"),
        ("openslide.objective-power", "20", "conflicts"),
        ("openslide.mpp-x", "NaN", "conflicts"),
        ("openslide.mpp-x", "0.235", "conflicts"),
        ("openslide.mpp-y", "", "invalid NDPI"),
    ],
)
def test_reject_invalid_scan_calibration(paths, scan, key, value, message) -> None:
    raw, cache, crop = paths
    scan.return_value.enter_result.properties[key] = value
    resolver = CalibrationResolver(raw, cache)
    with pytest.raises(ValueError, match=message):
        resolver.resolve(crop)
    resolver.save()
    assert not cache.exists()


def test_reject_unknown_units_and_recover_corrupt_cache(paths, scan) -> None:
    raw, cache, crop = paths
    _crop(crop, PhysicalSizeX=0.23, PhysicalSizeXUnit="pixel", PhysicalSizeY=0.23)
    with pytest.raises(ValueError, match="unsupported OME"):
        CalibrationResolver(raw, cache).resolve(crop)
    cache.parent.mkdir()
    cache.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid calibration cache"):
        CalibrationResolver(raw, cache)
    _crop(crop)
    resolver = CalibrationResolver(raw, cache, refresh=True)
    resolver.resolve(crop)
    resolver.save()
    assert CalibrationResolver(raw, cache).resolve(crop).window(20) == 448


def test_interrupted_cache_update_preserves_previous_snapshot(paths, scan, monkeypatch) -> None:
    raw, cache, crop = paths
    _crop(crop)
    resolver = CalibrationResolver(raw, cache)
    resolver.resolve(crop)
    resolver.save()
    before = cache.read_bytes()
    scan.return_value.enter_result.properties.update({
        "openslide.objective-power": "20",
        "openslide.mpp-x": "0.46",
        "openslide.mpp-y": "0.46",
    })
    fresh = CalibrationResolver(raw, cache, refresh=True)
    assert fresh.resolve(crop).window(20) == 224
    with monkeypatch.context() as context:
        context.setattr(Path, "replace", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            fresh.save()
    assert cache.read_bytes() == before
    assert list(cache.parent.iterdir()) == [cache]
    fresh.save()
    assert CalibrationResolver(raw, cache).resolve(crop).window(20) == 224
