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
from feature_extraction.artifacts import prepare_crop
from feature_extraction.calibration import Calibration


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path, Path, Path, Calibration]:
    relative = Path("Healthy", "Slide A", "0_0.ome.tiff")
    source = tmp_path / "Processed" / relative
    source.parent.mkdir(parents=True)
    pixels = np.full((467, 510, 3), (144, 70, 120), dtype=np.uint8)
    pixels[:224, :224] = 255
    tifffile.imwrite(source, pixels, photometric="rgb", tile=(128, 128), ome=True)
    return (
        source, relative, tmp_path / "Processed_v2", tmp_path / "qc",
        Calibration(20, 0.46, 0.46, "ndpi"),
    )


def test_resume_preserves_original_and_verified_artifacts(paths, monkeypatch) -> None:
    source, relative, output, qc, _ = paths
    before = source.read_bytes()
    crop = prepare_crop(*paths)
    assert crop.link == output / relative
    assert crop.link.is_symlink() and not crop.link.readlink().is_absolute()
    assert crop.link.resolve() == source
    assert crop.tile_size == 224
    assert crop.tiles.values.tolist() == [[0, 336, 112], [1, 112, 336], [2, 336, 336]]
    with Image.open(qc / relative.parent / "0_0_tiles_overlay.png") as preview:
        assert preview.size == (510, 467)
        assert preview.getpixel((224, 0)) == (0, 142, 131)
        assert preview.getpixel((447, 447)) == (0, 142, 131)
        assert preview.getpixel((0, 0)) == (255, 255, 255)
    assert not crop.has_features("hoptimus")
    tensor = torch.arange(3 * 1536, dtype=torch.float32).reshape(3, 1536)
    crop.save_features("hoptimus", tensor)
    assert crop.feature_path("hoptimus").name == "0_0_features_hoptimus.pt"
    monkeypatch.setattr(artifacts, "create_tiles", lambda *_: pytest.fail("Rebuilt grid"))
    resumed = prepare_crop(*paths)
    assert resumed.grid_hash == crop.grid_hash
    assert resumed.tiles.equals(crop.tiles)
    assert resumed.has_features("hoptimus")
    assert not resumed.has_features("uni2h")
    assert torch.equal(torch.load(resumed.feature_path("hoptimus"), weights_only=True), tensor)
    assert source.read_bytes() == before
    assert list(source.parent.iterdir()) == [source]


@pytest.mark.parametrize("filename", ["0_0_tiles.csv", "0_0_features_genbio.pt"])
def test_unverified_legacy_files_are_never_adopted(paths, filename) -> None:
    _, relative, output, _, _ = paths
    legacy = output / relative.parent / filename
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"legacy")
    with pytest.raises(ValueError, match="legacy"):
        prepare_crop(*paths)
    assert legacy.read_bytes() == b"legacy"


def test_grid_metadata_must_match_calibration(paths) -> None:
    prepare_crop(*paths)
    with pytest.raises(ValueError, match="Stale tile geometry"):
        prepare_crop(*paths[:-1], Calibration(40, 0.23, 0.23, "ndpi"))


def test_reordered_csv_rejected_even_with_updated_checksum(paths) -> None:
    crop = prepare_crop(*paths)
    csv = crop.link.with_name("0_0_tiles.csv")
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
    _, relative, output, _, _ = paths
    folder = output / relative.parent
    tensor = torch.zeros(3, 4608)
    if stage == "grid":
        target = folder / "0_0_tiles.csv"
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
