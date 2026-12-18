"""Verify that DG-SSM-MIL and PANTHER each select one extraction scale."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from dg_ssm_mil import config_loader as dg_config
from dg_ssm_mil.evaluate import load_trained_model
from dg_ssm_mil.visualize_attention import create_dataset_for_split
from feature_extraction.geometry import resolve_geometry
from feature_extraction.scales import digest, scale_tag
from panther import config_loader as panther_config
from panther.evaluate_panther import run_evaluation
from panther.panther_dataset import build_datasets
from panther.train_panther import MODEL_SCHEMA, component_embedding_paths, run_training
from panther.visualize_assignments import run_visualization


SCALES = ((None, 448), (5, 1792), (10, 896), (20, 448), (40, 224), ("native", 224))


def _config_file(tmp_path: Path, model: str, scale: int | str | None) -> Path:
    config_name = "config.yaml" if model == "panther" else "config.yml"
    source = Path(__file__).resolve().parents[1] / model / config_name
    config = yaml.safe_load(source.read_text())
    config.update(
        magnification=scale, data_root=str(tmp_path / "input"),
        output_dir=str(tmp_path / "results"), checkpoint_dir=str(tmp_path / "checkpoints"),
        train_ratio=1.0, val_ratio=0.0, test_ratio=0.0, feature_model="uni2h",
    )
    config["feature_model_input_dims"]["uni2h"] = 2
    if model == "panther":
        config["paths"]["run_dir"] = str(tmp_path)
    path = tmp_path / config_name
    path.write_text(yaml.safe_dump(config))
    return path


def _write_pair(
    slide: Path, target: int | str | None, width: int, value: float = 0.0,
) -> None:
    tag = f"_{scale_tag(target)}" if target is not None else ""
    csv = slide / f"part_01_tiles{tag}.csv"
    csv.write_text(f"id,x,y\n0,{width // 2},{width // 2}\n")
    feature = slide / f"part_01_features_uni2h{tag}.pt"
    torch.save(torch.tensor([[float(width), value]]), feature)
    if target is not None:
        grid = csv.with_suffix(".json")
        grid.write_text(json.dumps({
            "extraction_version": 3, "level": 0, "coordinate_convention": "center",
            "magnification": 40, "target_magnification": target,
            "tile_size": width, "csv_sha256": digest(csv),
        }))
        feature.with_suffix(".json").write_text(json.dumps({
            "extraction_version": 3, "model": "uni2h",
            "target_magnification": target, "grid_sha256": digest(grid),
        }))


@pytest.mark.parametrize("scale, width", SCALES)
def test_scale_selects_exact_pair_and_tissue_name(
    tmp_path: Path, scale: int | str | None, width: int,
) -> None:
    """Keep actual row pairing and the original image basename across all scales."""
    slide = tmp_path / "input" / "ClassA" / "slide"
    slide.mkdir(parents=True)
    for target, size in SCALES:
        _write_pair(slide, target, size)
    dg = dg_config.load_config(str(_config_file(tmp_path, "dg_ssm_mil", scale)))
    panther = panther_config.load_config(str(_config_file(tmp_path, "panther", scale)))
    tag = f"_{scale_tag(scale)}" if scale is not None else ""
    expected_suffix = f"_features_uni2h{tag}.pt"
    assert dg["feature_file_suffix"] == panther["feature_file_suffix"] == expected_suffix
    if scale is not None:
        assert Path(dg["paths"]["checkpoint"]).parent.name == scale_tag(scale)
        assert Path(panther["panther_results_root"]).name == scale_tag(scale)

    sample = create_dataset_for_split(dg, "train")[0]
    bags, _, records = build_datasets(panther, split_assignments={"ClassA/slide": "train"})
    assert sample["tissue_names"] == bags["train"][0]["tissue_names"] == ["part_01"]
    assert sample["features"].tolist() == bags["train"][0]["features"].tolist() == [[width, 0]]
    assert sample["coords"].tolist() == [[width / 2, width / 2]]
    csv = slide / f"part_01_tiles{tag}.csv"
    assert Path(sample["tiles_path"]) == Path(records[0]["tissues"][0]["tiles_path"]) == csv
    assert resolve_geometry(csv).tile_size == width


@pytest.mark.parametrize("requested, saved", [(20, None), (20, 10), (None, 20)])
def test_mismatched_checkpoint_rejected_before_bag_discovery(
    tmp_path: Path, requested: int | None, saved: int | None,
) -> None:
    """Both pipelines reject scale mismatches, including untagged checkpoints."""
    path = tmp_path / "best_model.pth"
    torch.save({
        "model_schema": MODEL_SCHEMA, "class_folders": ["ClassA"],
        "config": {} if saved is None else {"magnification": saved},
    }, path)
    panther_path = _config_file(tmp_path, "panther", requested)
    with pytest.raises(ValueError, match="Magnification mismatch"):
        load_trained_model(str(path), torch.device("cpu"), {"magnification": requested})
    for run in (run_evaluation, run_visualization):
        with pytest.raises(ValueError, match="Magnification mismatch"):
            run(str(panther_path))


def test_panther_scaled_cache_round_trip(tmp_path: Path) -> None:
    """Train and evaluate a tiny head, then simulate a cache from another scale."""
    for label in (0, 1):
        for index in range(4):
            slide = tmp_path / "input" / f"Class{label}" / f"slide{index}"
            slide.mkdir(parents=True)
            _write_pair(slide, 20, 448, value=5.0 * label)
    path = _config_file(tmp_path, "panther", 20)
    config = yaml.safe_load(path.read_text())
    config.update(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    config["prototype"].update(num_prototypes=2, patches_per_prototype=2, num_initializations=1)
    config["training"].update(epochs=1, batch_size=4)
    config["model"]["output_type"] = ["pi"]
    config["runtime"].update(device="cpu", num_workers=0)
    config["evaluation"].update(run_after_training=True, splits=["test"], confusion_matrix_dpi=40)
    config["visualization"]["run_after_training"] = False
    path.write_text(yaml.safe_dump(config))
    run_dir = run_training(str(path))
    manifest = json.loads((run_dir / "evaluation_results" / "evaluation_manifest.json").read_text())
    assert manifest["magnification"] == 20
    checkpoint = torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=False)
    assert checkpoint["config"]["feature_file_suffix"] == "_features_uni2h_20x.pt"
    assert checkpoint["models"]["pi"]["magnification"] == 20
    assert checkpoint["prototype_metadata"]["magnification"] == 20
    cache_path = component_embedding_paths(run_dir, "slide")["pi"]
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert cache["test"]["magnification"] == 20
    cache["test"]["magnification"] = 10
    torch.save(cache, cache_path)
    with pytest.raises(ValueError, match="Magnification mismatch"):
        run_evaluation(str(path))
