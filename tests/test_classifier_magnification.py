"""Synthetic in-place scale selection for CLAM, CAMIL and logistic regression."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml

from camil import config_loader as camil_config, dataset as camil_data
from camil.evaluate import evaluate_checkpoint as evaluate_camil
from camil.model import MODEL_SCHEMA as CAMIL_SCHEMA
from camil.visualize_attention import visualize_checkpoint as visualize_camil
from clam import config_loader as clam_config, dataset as clam_data
from clam.evaluate import evaluate_checkpoint as evaluate_clam
from clam.train import MODEL_SCHEMA as CLAM_SCHEMA
from clam.visualize_attention import load_checkpoint_model
from feature_extraction.scales import scale_tag, window_size
from logistic_regression import config_loader as lr_config, dataset as lr_data
from logistic_regression import run_seed_repeats
from logistic_regression.evaluate import evaluation_data_config


def _config_path(tmp_path: Path, loader, **settings) -> Path:
    filename = "config.yaml" if loader is camil_config else "config.yml"
    config = yaml.safe_load(Path(loader.__file__).with_name(filename).read_text())
    config.update(data_root=str(tmp_path / "Processed"), output_dir=str(tmp_path / "results"))
    config.update(settings)
    path = tmp_path / filename
    path.write_text(yaml.safe_dump(config))
    return path


def _pair(folder: Path, scale: int | str | None) -> None:
    tag = f"_{scale_tag(scale)}" if scale is not None else ""
    suffix = f"_features_uni2h{tag}.pt"
    feature = folder / f"one_crop{suffix}"
    grid = folder / f"one_crop_tiles{tag}.csv"
    side = window_size(40, scale) if scale is not None else 448
    grid.write_text(f"id,x,y\n0,{side // 2},{side // 2}\n1,{side * 3 // 2},{side // 2}\n")
    torch.save(torch.full((2, 1536), float(scale == 20)), feature)
    if scale is None:
        return
    target = {"extraction_version": 3, "target_magnification": scale}
    grid_info = grid.with_suffix(".json")
    grid_info.write_text(json.dumps({
        **target, "magnification": 40, "tile_size": side, "level": 0,
        "coordinate_convention": "center", "csv_sha256": hashlib.sha256(grid.read_bytes()).hexdigest(),
    }))
    feature.with_suffix(".json").write_text(json.dumps({
        **target, "model": "uni2h", "grid_sha256": hashlib.sha256(grid_info.read_bytes()).hexdigest(),
    }))


@pytest.mark.parametrize("loader,data", [
    (clam_config, clam_data), (camil_config, camil_data), (lr_config, lr_data),
])
def test_select_exact_scale_and_grid(tmp_path: Path, loader, data) -> None:
    """Unrelated scales must never create duplicate crops or supply a missing grid."""
    folder = tmp_path / "Processed" / "ClassA" / "slide"
    folder.mkdir(parents=True)
    for scale in (None, 5, 10, 20, 40, "native"):
        _pair(folder, scale)
    config_path = _config_path(tmp_path, loader)
    source = yaml.safe_load(config_path.read_text())
    assert source["magnification"] == 20
    for scale, tag in [(5, "_5x"), (10, "_10x"), (20, "_20x"), (40, "_40x"),
                       ("native", "_native"), (None, "")]:
        config_path.write_text(yaml.safe_dump({**source, "magnification": scale}))
        config = loader.load_config(str(config_path))
        assert config["feature_file_suffix"] == f"_features_uni2h{tag}.pt"
        dataset = data.create_bag_dataset(config, "train", train_ratio=1.0,
                                          val_ratio=0.0, test_ratio=0.0)
        assert len(dataset) == 1
        sample = dataset[0]
        assert sample["tissue_names"] == ["one_crop"]
        assert sample["provenance"]["tiles_paths"] == [str(folder / f"one_crop_tiles{tag}.csv")]
        assert sample["features"][0, 0] == float(scale == 20)
    source.pop("magnification")
    config_path.write_text(yaml.safe_dump(source))
    assert loader.load_config(str(config_path))["feature_file_suffix"] == "_features_uni2h.pt"
    (folder / "one_crop_tiles_20x.csv").rename(folder / "moved.csv")
    config_path.write_text(yaml.safe_dump({**source, "magnification": 20}))
    with pytest.raises(ValueError, match="Missing grid"):
        data.create_bag_dataset(loader.load_config(str(config_path)), "train")


@pytest.mark.parametrize("scale", [None, 10, "native"])
def test_mismatched_scale_rejected_before_dataset_access(tmp_path: Path, scale) -> None:
    """Evaluation and visualization must not reuse differently scaled checkpoints."""
    frozen = {"magnification": scale} if scale is not None else {}
    checkpoint = tmp_path / "model.pth"
    runtime = _config_path(tmp_path, clam_config, paths={"checkpoint": str(checkpoint)})
    torch.save({"model_schema": CLAM_SCHEMA, "config": frozen, "class_folders": [],
                "model_state_dict": {}, "bag_level": "slide"}, checkpoint)
    with pytest.raises(ValueError, match="Magnification mismatch"):
        evaluate_clam(str(runtime))
    with pytest.raises(ValueError, match="Magnification mismatch"):
        load_checkpoint_model(str(checkpoint), torch.device("cpu"), {"magnification": 20})
    runtime = _config_path(tmp_path, camil_config)
    torch.save({"model_schema": CAMIL_SCHEMA, "config": frozen}, checkpoint)
    for action in (evaluate_camil, visualize_camil):
        with pytest.raises(ValueError, match="Magnification mismatch"):
            action(str(runtime), str(checkpoint))
    with pytest.raises(ValueError, match="Magnification mismatch"):
        evaluation_data_config(frozen, {"magnification": 20})


def test_missing_scaled_suffix_cannot_select_legacy() -> None:
    """A malformed tagged checkpoint cannot use the old default file name."""
    with pytest.raises(ValueError, match="feature_file_suffix"):
        clam_data.create_bag_dataset({"magnification": 20}, "train")


def test_repeat_studies_keep_legacy_outputs_separate(tmp_path: Path, monkeypatch) -> None:
    """Switching magnification must never resume another scale's seed study."""
    config = _config_path(tmp_path, lr_config)
    legacy = tmp_path / "study"
    monkeypatch.setattr(run_seed_repeats, "SOURCE_CONFIG", config)
    monkeypatch.setattr(run_seed_repeats, "LEGACY_STUDY_DIR", legacy)
    monkeypatch.setattr(run_seed_repeats, "STUDY_DIR", legacy)
    for scale, name in [(None, "study"), (20, "study_20x"), ("native", "study_native")]:
        _config_path(tmp_path, lr_config, magnification=scale)
        run_seed_repeats.initialize_study()
        assert run_seed_repeats.STUDY_DIR == tmp_path / name
        manifest = json.loads((tmp_path / name / "study_manifest.json").read_text())
        assert manifest["magnification"] == scale
