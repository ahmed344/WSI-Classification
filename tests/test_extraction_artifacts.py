"""Exercise calibrated crop publication and restart checks on real tiled TIFFs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from PIL import Image

from feature_extraction import artifacts
from feature_extraction.artifacts import GridSpec, prepare_crop
from feature_extraction.scales import paired_tiles
from feature_extraction.calibration import Calibration


@pytest.fixture
def paths(tmp_path: Path) -> tuple[GridSpec, Path]:
    relative = Path("Healthy", "Slide A", "0_0.ome.tiff")
    source = tmp_path / "Processed" / relative
    source.parent.mkdir(parents=True)
    pixels = np.full((467, 510, 3), (144, 70, 120), dtype=np.uint8)
    pixels[:224, :224] = 255
    tifffile.imwrite(source, pixels, photometric="rgb", tile=(128, 128), ome=True)
    spec = GridSpec(source, Calibration(20, 0.46, 0.46, "ndpi"), 20)
    spec.selection.write_bytes(b",id,x,y\n0,0,224,224\n")
    return spec, tmp_path / "qc"


def test_resume_preserves_original_and_verified_artifacts(paths, monkeypatch) -> None:
    spec, qc = paths
    source = spec.source
    before = source.read_bytes()
    selected = spec.selection.read_bytes()
    crop = prepare_crop(*paths)
    assert crop.source == source
    assert crop.tile_size == 224
    assert crop.tiles.values.tolist() == [[0, 336, 112], [1, 112, 336], [2, 336, 336]]
    with Image.open(qc / "20x/Healthy/Slide A/0_0_tiles_overlay.png") as preview:
        assert preview.size == (510, 467)
        assert preview.getpixel((224, 0)) == (0, 142, 131)
        assert preview.getpixel((447, 447)) == (0, 142, 131)
        assert preview.getpixel((0, 0)) == (255, 255, 255)
    assert not crop.has_features("hoptimus")
    tensor = torch.arange(3 * 1536, dtype=torch.float32).reshape(3, 1536)
    crop.save_features("hoptimus", tensor)
    assert crop.feature_path("hoptimus").name == "0_0_features_hoptimus_20x.pt"
    assert paired_tiles(crop.feature_path("hoptimus"), "_features_hoptimus_20x.pt") == spec.grid
    # Reading an existing grid must not repeat the expensive HSV filter.
    derive = artifacts.derive_tiles
    monkeypatch.setattr(artifacts, "derive_tiles", lambda selection, dims, side: derive(selection, dims, side))
    resumed = prepare_crop(*paths)
    assert resumed.grid_hash == crop.grid_hash
    assert resumed.tiles.equals(crop.tiles)
    assert resumed.has_features("hoptimus")
    assert not resumed.has_features("uni2h")
    assert torch.equal(torch.load(resumed.feature_path("hoptimus"), weights_only=True), tensor)
    assert source.read_bytes() == before
    assert spec.selection.read_bytes() == selected


@pytest.mark.parametrize("filename", ["0_0_tiles_20x.csv", "0_0_features_genbio_20x.pt"])
def test_unverified_legacy_files_are_never_adopted(paths, filename) -> None:
    spec, _ = paths
    legacy = spec.source.with_name(filename)
    legacy.write_bytes(b"legacy")
    with pytest.raises(ValueError, match="Unverified"):
        prepare_crop(*paths)
    assert legacy.read_bytes() == b"legacy"


def test_grid_metadata_must_match_calibration(paths) -> None:
    prepare_crop(*paths)
    with pytest.raises(ValueError, match="Stale tile geometry"):
        prepare_crop(GridSpec(paths[0].source, Calibration(40, 0.23, 0.23, "ndpi"), 20), paths[1])


def test_changed_selection_invalidates_grid_and_saved_bag(paths) -> None:
    spec, qc = paths
    crop = prepare_crop(spec, qc)
    crop.save_features("uni2h", torch.ones(3, 1536))
    spec.selection.write_text("id,x,y\n")
    with pytest.raises(ValueError, match="selection"):
        prepare_crop(spec, qc)
    with pytest.raises(ValueError, match="selection"):
        paired_tiles(crop.feature_path("uni2h"), "_features_uni2h_20x.pt")


def test_different_targets_and_legacy_files_stay_separate(paths) -> None:
    spec, qc = paths
    old = spec.path("_features_hoptimus.pt")
    old.write_bytes(b"untagged")
    existing = spec.selection.read_bytes()
    for target, tag, count in [(20, "20x", 3), (10, "10x", 1), ("native", "native", 3)]:
        grid = GridSpec(spec.source, spec.calibration, target)
        crop = prepare_crop(grid, qc)
        crop.save_features("hoptimus", torch.zeros(count, 1536))
        assert crop.has_features("hoptimus")
        feature = crop.feature_path("hoptimus")
        assert paired_tiles(feature, f"_features_hoptimus_{tag}.pt") == grid.grid
    assert len(list(spec.source.parent.glob("*.pt"))) == 4
    assert old.read_bytes() == b"untagged"
    assert spec.selection.read_bytes() == existing
    # Even though the native grid has the same width, the target tags must agree.
    receipt = spec.path("_features_hoptimus_20x.json")
    receipt.write_bytes(spec.path("_features_hoptimus_native.json").read_bytes())
    with pytest.raises(ValueError, match="Inconsistent"):
        paired_tiles(receipt.with_suffix(".pt"), "_features_hoptimus_20x.pt")


def test_reordered_csv_rejected_even_with_updated_checksum(paths) -> None:
    crop = prepare_crop(*paths)
    csv = crop.source.with_name("0_0_tiles_20x.csv")
    reordered = crop.tiles.iloc[::-1].copy()
    reordered["id"] = range(len(reordered))
    reordered.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Changed tile CSV"):
        prepare_crop(*paths)
    sidecar = csv.with_suffix(".json")
    record = json.loads(sidecar.read_text())
    record["csv_sha256"] = hashlib.sha256(csv.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid center grid or order"):
        prepare_crop(*paths)


def test_tensor_resume_requires_valid_receipt_hash_and_shape(paths) -> None:
    crop = prepare_crop(*paths)
    path = crop.feature_path("uni2h")
    with pytest.raises(ValueError, match="expected feature shape"):
        crop.save_features("uni2h", torch.zeros(3, 4608))
    assert not path.exists()
    torch.save(torch.zeros(3, 1536), path)
    with pytest.raises(ValueError, match="Unverified"):
        crop.has_features("uni2h")
    path.unlink()
    crop.save_features("uni2h", torch.zeros(3, 1536))
    torch.save(torch.zeros(2, 1536), path)
    with pytest.raises(ValueError, match="Stale or changed"):
        crop.has_features("uni2h")
    receipt = path.with_suffix(".json")
    record = json.loads(receipt.read_text())
    record["tensor_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="expected feature shape"):
        crop.has_features("uni2h")


@pytest.mark.parametrize("stage", ["grid", "tensor"])
def test_interrupted_publication_never_exposes_partial_bag(paths, stage, monkeypatch) -> None:
    spec, _ = paths
    folder = spec.source.parent
    tensor = torch.zeros(3, 4608)
    if stage == "grid":
        target = folder / "0_0_tiles_20x.csv"
    else:
        crop = prepare_crop(*paths)
        target = crop.feature_path("genbio")

    original_replace = Path.replace

    def interrupt(temp: Path, destination: Path) -> Path:
        if destination == target:
            raise OSError("interrupted")
        return original_replace(temp, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            if stage == "grid":
                prepare_crop(*paths)
            else:
                crop.save_features("genbio", tensor)
    assert not target.exists()
    assert not list(folder.glob("*.tmp"))
    resumed = prepare_crop(*paths)
    assert not resumed.has_features("genbio")
    resumed.save_features("genbio", tensor)
    assert resumed.has_features("genbio")
