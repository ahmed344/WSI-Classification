"""Verify DG and PANTHER geometry using sampled, synthetic multi-tissue bags."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from dg_ssm_mil import visualize_attention as dg
from panther import visualize_assignments as panther
from panther.panther_dataset import PantherSlideDataset, discover_slide_records


def _write_slide(root: Path, legacy: bool) -> None:
    """Write three tiles per tissue. A uniform four-tile cap keeps rows 0 and 2."""
    slide = root / "ClassA" / "slide"
    slide.mkdir(parents=True)
    for tissue, width in (("a", 448 if legacy else 224), ("b", 448)):
        centers = np.arange(3) * width + width // 2
        csv_path = slide / f"{tissue}_tiles.csv"
        pd.DataFrame({"id": range(3), "x": centers, "y": width // 2}).to_csv(
            csv_path, index=False
        )
        torch.save(torch.arange(6).float().reshape(3, 2), slide / f"{tissue}_features.pt")
        (slide / f"{tissue}.ome.tiff").touch()
        if not legacy:
            csv_path.with_suffix(".json").write_text(json.dumps({
                "extraction_version": 2,
                "level": 0,
                "coordinate_convention": "center",
                "magnification": 20 if width == 224 else 40,
                "tile_size": width,
            }), encoding="utf-8")


@pytest.mark.parametrize("legacy", [False, True])
def test_dg_slide_geometry_and_top_tile_rows(tmp_path, monkeypatch, legacy):
    """Render a slide prediction per tissue with matching raw CSV rows and scores."""
    root = tmp_path / "data"
    _write_slide(root, legacy)
    config = {
        "data_root": str(root), "device": "cpu", "bag_level": "slide",
        "train_ratio": 1.0, "val_ratio": 0.0, "test_ratio": 0.0, "random_seed": 1,
        "input_dim": 2, "feature_model_suffixes": {"default": "_features.pt"},
        "tile_sampling": "uniform", "max_tiles_per_tissue_train": 4,
        "normalize_coordinates": True,
    }
    model = Mock(return_value={
        "logits": torch.tensor([[2.0, 1.0]]),
        "attention_weights": torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
    })
    checkpoint = {"config": config, "class_folders": ["ClassA", "ClassB"]}
    monkeypatch.setattr(dg, "load_trained_model", lambda *_: (model, checkpoint))
    render = Mock()
    monkeypatch.setattr(dg, "visualize_attention_heatmap", render)
    output = tmp_path / "maps"
    summary = dg.generate_attention_heatmaps(
        config, "dummy", str(output), "train", None, legacy_tile_offset=legacy
    )
    model.assert_called_once()
    assert [row["tissue_name"] for row in summary] == ["a", "b"]
    exported = pd.read_csv(output / "top_attention_tiles_train.csv")
    assert exported.tile_index.tolist() == [2, 0, 2, 0]
    np.testing.assert_allclose(exported.attention, [0.2, 0.1, 0.4, 0.3])
    for index, row in enumerate(summary):
        width = 448 if legacy or index == 1 else 224
        first = width if legacy else width // 2
        args = render.call_args_list[index].kwargs
        assert row["tile_size"] == args["tile_size"] == width
        assert row["legacy_tile_offset"] is legacy
        assert row["attention_mass"] == pytest.approx((0.3, 0.7)[index])
        np.testing.assert_array_equal(
            args["tile_coords"], [[first, first], [first + 2 * width, first]]
        )
        top = row["top_tiles"][0]
        assert top["tile_index"] == 2
        assert (top["x"], top["y"]) == (first + 2 * width, first)
        assert exported.x.iloc[2 * index] == top["x"]


@pytest.mark.parametrize("legacy", [False, True])
def test_panther_per_tissue_overlay_footprint(tmp_path, monkeypatch, legacy):
    """Check actual colored pixels, label order, and geometry in the manifest."""
    root = tmp_path / "data"
    _write_slide(root, legacy)
    _, records = discover_slide_records(root, "_features.pt")
    dataset = PantherSlideDataset(records, 2, max_tiles_per_slide=4, tile_sampling="uniform")
    config = {
        "data_root": str(root), "random_seed": 42,
        "tile_sampling": "uniform", "max_tiles_per_slide": 4,
    }
    settings = {
        "tile_size": 448, "legacy_tile_offset": legacy, "save_individual_tissues": True,
        "save_mixture_proportions": False, "alpha": 1.0, "downsample": 112, "dpi": 50,
    }
    encoder = Mock(return_value={
        "representation": torch.ones(1, 2),
        "assignments": torch.eye(2).repeat(2, 1)[None],
        "mixture_weights": torch.tensor([[0.5, 0.5]]),
    })
    preview = np.full((8, 16, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(panther, "load_image_preview", lambda *_: (preview, (1792, 896)))
    monkeypatch.setattr(panther, "save_slide_overview", Mock())
    colors = panther.get_default_color_map(2)
    result = panther._visualize_slide(
        dataset, 0, encoder, torch.nn.Identity(), ["ClassA", "ClassB"], torch.device("cpu"),
        config, settings, tmp_path / "maps", "test", colors,
    )
    assert [row["tissue_name"] for row in result["tissues"]] == ["a", "b"]
    for row in result["tissues"]:
        size = 4 if legacy or row["tissue_name"] == "b" else 2
        assert row["tile_size"] == size * 112
        assert row["legacy_tile_offset"] is legacy
        offset = size // 2 if legacy else 0
        expected = preview.copy()
        for label in (0, 1):
            left = offset + 2 * label * size
            expected[offset:offset + size, left:left + size] = colors[label]
        with Image.open(row["assignment_map"]) as image:
            np.testing.assert_array_equal(np.asarray(image), expected)


def test_dg_uses_full_tissue_frame_for_shifted_tiles():
    """Keep offsets visible when a selected tile does not touch the origin."""
    axis = Mock()
    centers = np.array([[448.0, 448.0]])
    dg.draw_attention_rectangles(axis, centers, np.array([1.0]), 448)
    dg.configure_spatial_axis(axis, centers, 448, dimensions=(1792, 896))
    rectangle = axis.add_patch.call_args.args[0]
    assert rectangle.get_xy() == (224, 224)
    assert rectangle.get_width() == rectangle.get_height() == 448
    axis.set_xlim.assert_called_once_with(0, 1792)
    axis.set_ylim.assert_called_once_with(896, 0)


@pytest.mark.parametrize("module", [dg, panther])
def test_legacy_geometry_is_opt_in(monkeypatch, module):
    """Require the explicit switch to reinterpret coordinates."""
    monkeypatch.setattr(sys, "argv", ["visualize"])
    assert not module.parse_args().legacy_tile_offset
    monkeypatch.setattr(sys, "argv", ["visualize", "--legacy-tile-offset"])
    assert module.parse_args().legacy_tile_offset
