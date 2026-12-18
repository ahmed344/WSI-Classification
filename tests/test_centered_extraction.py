"""Regression coverage for level-zero selection, embedding inputs and CLI behavior."""

import json
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import pytest
import tifffile
import torch
from PIL import Image
from torchvision.transforms import Resize

from feature_extraction import calibration
from feature_extraction.dataset import WSI_tiles
from feature_extraction.encoders import Encoder, NORMALIZATION, preprocessing
from feature_extraction.geometry import resolve_geometry
from feature_extraction.pipeline import main
from feature_extraction.scales import check_magnification, window_size
from feature_extraction.utils import derive_tiles


def _image(path: Path, side: int) -> np.ndarray:
    """Include a blank cell, threshold cases and incomplete but colored borders."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(30, 190, (side * 2 + 95, side * 3 + side - 1, 3), dtype=np.uint8)
    rgb[:side, :side] = 255
    rgb[:side, side:3*side] = 255
    rgb[:side//4, side:3*side] = (120, 25, 82)
    rgb[0, 2*side] = 255  # one pixel below the fourth-quartile threshold
    tifffile.imwrite(path, rgb, tile=(128, 128), photometric="rgb", ome=True)
    return rgb


@pytest.mark.parametrize("side", [224, 448])
def test_exact_mask_and_centered_pixels(tmp_path, side):
    path = tmp_path / "source.ome.tiff"
    image = _image(path, side)
    with openslide.OpenSlide(path) as slide:
        # Reuse selected parents at 448. At 224, filter each child independently.
        points = [(224, 224), (672, 224)] if side == 224 else [
            (672, 224), (224, 672), (672, 672), (1120, 672)
        ]
        tiles = derive_tiles(pd.DataFrame(points, columns=["x", "y"]), slide.dimensions, side, slide)
    expected = []
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (0, 10, 0), (180, 255, 220))
    for top in range(0, image.shape[0] - side + 1, side):
        for left in range(0, image.shape[1] - side + 1, side):
            if np.quantile(mask[top:top+side, left:left+side], 0.75) > 0:
                expected.append((left + side//2, top + side//2))
    assert len(expected) == 4
    assert list(zip(tiles.x, tiles.y)) == expected
    ds = WSI_tiles(path, tiles, (side, side))
    for i, (x, y) in enumerate(expected):
        left, top = x - side//2, y - side//2
        np.testing.assert_array_equal(ds[i], image[top:top+side, left:left+side])
    ds.close()
    bad = WSI_tiles(path, pd.DataFrame({"x": [0], "y": [side]}), (side, side))
    with pytest.raises(ValueError, match="outside"):
        bad[0]
    bad.close()


@pytest.mark.parametrize("model", ["hoptimus", "uni2h", "genbio"])
@pytest.mark.parametrize("side", [224, 448, 896, 1792])
def test_encoder_normalization_and_resize(model, side):
    pixels = np.full((side, side, 3), [10, 100, 230], dtype=np.uint8)
    transform = preprocessing(model, side)
    resize_count = sum(isinstance(t, Resize) for t in transform.transforms)
    assert resize_count == int(side > 224)
    result = transform(Image.fromarray(pixels))
    assert result.shape == (3, 224, 224)
    mean, std = NORMALIZATION[model]
    expected = (np.array([10, 100, 230])/255 - mean) / std
    np.testing.assert_allclose(result[:, 0, 0], expected, atol=1e-6)


def test_tiling_cli_and_mock_genbio_preserve_order(tmp_path, monkeypatch):
    folder = tmp_path / "Processed/Healthy/slide A"
    folder.mkdir(parents=True)
    source = folder / "test.ome.tiff"
    _image(source, 224)
    selection = folder / "test_tiles.csv"
    contents = b"id,x,y\n0,224,224\n1,672,224\n"
    selection.write_bytes(contents)
    qc = tmp_path / "qc"
    raw = tmp_path / "Raw"
    raw.mkdir()
    (raw / "slide A.ndpi").touch()
    monkeypatch.setattr(calibration, "_read_scan",
                        lambda _: calibration.Calibration(20, 0.46, 0.46, "ndpi"))
    options = [
        "--input-root", str(tmp_path / "Processed"),
        "--raw-root", str(raw), "--qc-root", str(qc), "--num-workers", "0",
        "--crop", "Healthy/slide A/test.ome.tiff", "--batch-size", "3",
    ]
    main("genbio", [*options, "--dry-run"])
    assert not qc.exists() and set(folder.iterdir()) == {source, selection}
    main(None, options)
    assert selection.read_bytes() == contents
    grid = pd.read_csv(folder / "test_tiles_20x.csv")
    assert len(grid) == 4

    class FakeModel(torch.nn.Module):
        def forward(self, batch):
            return batch[:, 0, 0, 0].unsqueeze(1).expand(-1, 4608)

    monkeypatch.setattr("feature_extraction.encoders._load_model", lambda *_: FakeModel())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    main("genbio", options)
    tensor = torch.load(folder / "test_features_genbio_20x.pt", weights_only=True)
    assert tensor.shape == (len(grid), 4608)
    ds = WSI_tiles(source, grid, (224, 224), preprocessing("genbio", 224))
    torch.testing.assert_close(tensor[:, 0], torch.stack([ds[i][0, 0, 0] for i in range(len(ds))]))
    ds.close()
    monkeypatch.setattr(Encoder, "__init__", lambda *_: pytest.fail("Reloaded encoder"))
    main("genbio", options)
    with pytest.raises(SystemExit):
        main(None, [*options, "--magnification", "30"])
    with pytest.raises(FileNotFoundError, match="Unknown crop"):
        main(None, [*options, "--crop", "Healthy/slide A/missing.ome.tiff"])


def test_geometry_never_shifts_corrected_centers(tmp_path):
    path = tmp_path / "Processed/C/S/test_tiles_20x.csv"
    path.parent.mkdir(parents=True)
    xy = np.array([[112, 112]])
    with pytest.raises(ValueError, match="Missing"):
        resolve_geometry(path)
    metadata = dict(extraction_version=3, target_magnification=20, level=0, coordinate_convention="center",
                    magnification=20, tile_size=224)
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps(metadata))
    assert resolve_geometry(path).tile_size == 224
    np.testing.assert_array_equal(resolve_geometry(path).centers(xy), xy)
    with pytest.raises(ValueError, match="legacy"):
        resolve_geometry(path, legacy_offset=True)
    sidecar.write_text(json.dumps({**metadata, "tile_size": 448}))
    with pytest.raises(ValueError, match="Invalid"):
        resolve_geometry(path)
    old = resolve_geometry(None, 448, True)
    np.testing.assert_array_equal(old.centers(xy), [[336, 336]])
    np.testing.assert_array_equal(xy, [[112, 112]])


@pytest.mark.parametrize("native,widths", [(20, [896, 448, 224]), (40, [1792, 896, 448, 224])])
def test_nominal_windows(native, widths):
    assert [window_size(native, target) for target in (5, 10, 20, 40) if target <= native] == widths
    assert window_size(native, "native") == 224
    with pytest.raises(ValueError, match="upscaling"):
        window_size(20, 40)
    with pytest.raises(ValueError, match="suffix"):
        check_magnification({"magnification": 20}, {
            "magnification": 20, "feature_file_suffix": "_features_uni2h_native.pt"
        })


def test_skip_report_empty_crops_and_storage_estimates(tmp_path, monkeypatch, capsys):
    root, raw = tmp_path / "Processed", tmp_path / "Raw"
    raw.mkdir()
    for native in (20, 40):
        slide = root / "Class" / str(native)
        slide.mkdir(parents=True)
        (raw / f"{native}.ndpi").touch()
        for i in range(2):
            _image(slide / f"{i}.ome.tiff", 224)
            (slide / f"{i}_tiles.csv").write_text("id,x,y\n0,224,224\n")
    monkeypatch.setattr(calibration, "_read_scan", lambda path: calibration.Calibration(
        int(path.stem), 9.2 / int(path.stem), 9.2 / int(path.stem), "ndpi"))
    args = ["--processed-root", str(root), "--raw-root", str(raw), "--dry-run"]
    before = set(root.rglob("*"))
    main("uni2h", args + ["--magnification", "40"])
    report = capsys.readouterr().out
    assert report.count("Skipped Class/20:") == 1
    assert "49,152 bytes" in report and "Upper bound" in report
    main("genbio", args + ["--magnification", "5"])
    assert capsys.readouterr().out.count("Empty crop at 5x") == 4
    assert set(root.rglob("*")) == before
    main(None, args[:-1] + ["--magnification", "5"])
    assert capsys.readouterr().out.count("Empty crop at 5x") == 4
    assert not list(root.rglob("*_tiles_5x.csv"))
