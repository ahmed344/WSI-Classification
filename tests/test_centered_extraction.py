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
from feature_extraction.utils import create_tiles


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
        tiles = create_tiles(slide, side)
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
@pytest.mark.parametrize("side", [224, 448])
def test_encoder_normalization_and_resize(model, side):
    pixels = np.full((side, side, 3), [10, 100, 230], dtype=np.uint8)
    transform = preprocessing(model, side)
    resize_count = sum(isinstance(t, Resize) for t in transform.transforms)
    assert resize_count == int(side == 448)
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
    output = tmp_path / "Processed_v2"
    qc = tmp_path / "qc"
    raw = tmp_path / "Raw"
    raw.mkdir()
    (raw / "slide A.ndpi").touch()
    monkeypatch.setattr(calibration, "_read_scan",
                        lambda _: calibration.Calibration(20, 0.46, 0.46, "ndpi"))
    options = [
        "--input-root", str(tmp_path / "Processed"), "--output-root", str(output),
        "--raw-root", str(raw), "--qc-root", str(qc), "--num-workers", "0",
        "--crop", "Healthy/slide A/test.ome.tiff", "--batch-size", "3",
    ]
    main("genbio", [*options, "--dry-run"])
    assert not output.exists() and not qc.exists()
    main(None, options)
    dest = output / "Healthy/slide A"
    assert (dest / "test.ome.tiff").resolve() == source
    grid = pd.read_csv(dest / "test_tiles.csv")
    assert len(grid) == 4

    class FakeModel(torch.nn.Module):
        def forward(self, batch):
            return batch[:, 0, 0, 0].unsqueeze(1).expand(-1, 4608)

    monkeypatch.setattr("feature_extraction.encoders._load_model", lambda *_: FakeModel())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    main("genbio", options)
    tensor = torch.load(dest / "test_features_genbio.pt", weights_only=True)
    assert tensor.shape == (len(grid), 4608)
    ds = WSI_tiles(source, grid, (224, 224), preprocessing("genbio", 224))
    torch.testing.assert_close(tensor[:, 0], torch.stack([ds[i][0, 0, 0] for i in range(len(ds))]))
    ds.close()
    monkeypatch.setattr(Encoder, "__init__", lambda *_: pytest.fail("Reloaded encoder"))
    main("genbio", options)
    with pytest.raises(SystemExit):
        main(None, [*options, "--output-root", str(tmp_path / "Processed")])
    with pytest.raises(FileNotFoundError, match="Unknown crop"):
        main(None, [*options, "--crop", "Healthy/slide A/missing.ome.tiff"])


def test_geometry_never_shifts_corrected_centers(tmp_path):
    path = tmp_path / "Processed_v2/C/S/test_tiles.csv"
    path.parent.mkdir(parents=True)
    xy = np.array([[112, 112]])
    with pytest.raises(ValueError, match="Missing"):
        resolve_geometry(path)
    metadata = dict(extraction_version=2, level=0, coordinate_convention="center",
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
