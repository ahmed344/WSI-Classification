"""Validate CAMIL configuration and resolve isolated training-run paths."""

from __future__ import annotations

import copy
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from clam.config_loader import resolve_feature_file_suffix, resolve_input_dim
from feature_extraction.scales import normalize_magnification


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load annotated defaults with optional YAML overrides; resolve relative paths."""
    default_path = Path(__file__).with_name("config.yaml")
    path = Path(config_path).expanduser().resolve() if config_path else default_path
    with default_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config_path:
        with path.open(encoding="utf-8") as stream:
            overrides = yaml.safe_load(stream)
        if not isinstance(overrides, dict):
            raise ValueError("Configuration must contain a YAML mapping.")
        # A pre-multiscale YAML with no target refers to the original unsuffixed files.
        config["magnification"] = overrides.get("magnification")
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key] = {**config[key], **value}
            else:
                config[key] = value
    validate_config(config)
    config["magnification"] = normalize_magnification(config.get("magnification"))
    config["input_dim"] = resolve_input_dim(config)
    config["feature_file_suffix"] = resolve_feature_file_suffix(config)
    for key in ("data_root", "output_dir"):
        config[key] = str(_resolve(config[key], path.parent))
    for key in ("checkpoint", "evaluation_output", "attention_output"):
        value = config["paths"].get(key)
        config["paths"][key] = str(_resolve(value, path.parent)) if value is not None else None
    return config


def _resolve(value: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Paths must be nonempty strings or null for optional paths.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def validate_config(config: dict[str, Any]) -> None:
    """Fail early on invalid model, sampling, training and evaluation settings."""
    positive = ("num_classes", "hidden_dim", "heads", "dim_head", "num_landmarks",
                "pinv_iterations", "residual_kernel", "neighbor_attention_dim",
                "attention_dim", "candidate_neighbors", "neighbors", "batch_size",
                "gradient_accumulation_steps", "validation_batch_size",
                "evaluation_batch_size", "slide_evaluation_batch_size",
                "prefetch_factor", "epochs", "patience")
    for key in positive + ("num_workers", "min_epochs_before_early_stopping",
                           "lr_scheduler_patience_cls", "random_seed"):
        value = config.get(key)
        minimum = 1 if key in positive else 0
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    if config["num_classes"] < 2:
        raise ValueError("num_classes must be at least two.")
    if config["neighbors"] > config["candidate_neighbors"]:
        raise ValueError("neighbors cannot exceed candidate_neighbors.")
    if config["residual_kernel"] % 2 != 1:
        raise ValueError("residual_kernel must be odd.")
    if config["residual"] and config["dim_head"] % config["heads"]:
        raise ValueError("dim_head must be divisible by heads with the upstream residual.")
    for key in ("residual", "use_weighted_sampler", "use_class_weighted_loss"):
        if not isinstance(config.get(key), bool):
            raise ValueError(f"{key} must be boolean.")
    choices = {"bag_level": ("tissue", "slide"), "graph_scope": ("tissue", "slide"),
               "feature_normalization": ("none", "l2", "layer_norm"),
               "tile_sampling": ("random", "uniform", "first"),
               "best_checkpoint_metric": ("loss", "accuracy", "balanced_accuracy",
                                          "macro_f1", "slide_balanced_accuracy")}
    for key, options in choices.items():
        if config.get(key) not in options:
            raise ValueError(f"{key} must be one of {options}.")
    numeric = ("train_ratio", "val_ratio", "test_ratio", "dropout", "lr_cls",
               "weight_decay_cls", "lr_scheduler_factor_cls", "q", "epsilon")
    for key in numeric:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
    ratios = [config[f"{split}_ratio"] for split in ("train", "val", "test")]
    if min(ratios) < 0 or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("Split ratios must be nonnegative and sum to one.")
    if ratios[0] <= 0 or ratios[1] <= 0:
        raise ValueError("Training and validation ratios must be positive.")
    for key in ("dropout", "epsilon"):
        if not 0 <= config[key] < 1:
            raise ValueError(f"{key} must be in [0,1).")
    if not 0 <= config["q"] <= 1:
        raise ValueError("q must be in [0,1].")
    if config["lr_cls"] <= 0 or config["weight_decay_cls"] < 0:
        raise ValueError("lr_cls must be positive and weight_decay_cls nonnegative.")
    if not 0 < config["lr_scheduler_factor_cls"] < 1:
        raise ValueError("lr_scheduler_factor_cls must be in (0,1).")
    for key in ("max_tiles_per_bag", "evaluation", "paths"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"{key} must be a mapping.")
    for value in config["max_tiles_per_bag"].values():
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("Tile caps must be positive integers or null.")
    evaluation = config["evaluation"]
    if evaluation.get("supplementary_bag_level") not in (None, "tissue", "slide"):
        raise ValueError("supplementary_bag_level must be null, tissue or slide.")
    if not isinstance(evaluation.get("include_train"), bool):
        raise ValueError("evaluation.include_train must be boolean.")
    if not isinstance(evaluation.get("run_after_training"), bool):
        raise ValueError("evaluation.run_after_training must be boolean.")
    if not isinstance(config.get("device"), str):
        raise ValueError("device must be a string.")

    validate_visualization(config.get("visualization"))


def validate_visualization(settings: dict[str, Any]) -> None:
    """Validate runtime heatmap controls without changing the saved model contract."""
    if not isinstance(settings, dict):
        raise ValueError("visualization must be a mapping.")
    for key in ("run_after_training", "use_all_tiles", "save_tile_scores", "evidence"):
        if type(settings.get(key)) is not bool:
            raise ValueError(f"visualization.{key} must be boolean.")
    splits = settings.get("splits")
    if (not isinstance(splits, list) or not splits
            or any(split not in ("train", "val", "test") for split in splits)
            or len(set(splits)) != len(splits)):
        raise ValueError("visualization.splits must be a nonempty unique list of train, val, test.")
    samples = settings.get("samples")
    if samples is not None and (not isinstance(samples, list) or any(
            not isinstance(item, str) or len(item.split("/")) not in (2, 3)
            or any(part in ("", ".", "..") for part in item.split("/"))
            for item in samples)):
        raise ValueError("visualization.samples must be null or a list of Class/Slide[/Tissue] IDs.")
    for key in ("tile_size", "thumbnail_size", "dpi", "render_workers"):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(f"visualization.{key} must be a positive integer.")
    cap = settings.get("max_bags")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("visualization.max_bags must be a positive integer or null.")
    if settings.get("attention_source") not in ("mil", "neighbor", "both"):
        raise ValueError("visualization.attention_source must be mil, neighbor or both.")

    if settings.get("evidence_target") not in ("logit", "centered_logit"):
        raise ValueError("visualization.evidence_target must be logit or centered_logit.")
    classes = settings.get("evidence_classes")
    if classes is not None and (not isinstance(classes, list) or not classes
            or any(not isinstance(name, str) or not name.strip() for name in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("visualization.evidence_classes must be null or a nonempty unique list of names.")


def allocate_training_run(config: dict[str, Any]) -> Path:
    """Create a new dated output directory, or honor an explicit checkpoint path."""
    checkpoint = config["paths"].get("checkpoint")
    if checkpoint:
        run_dir = Path(checkpoint).parent
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        root = Path(config["output_dir"]) / "camil"
        root.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        suffix = 0
        while True:
            run_dir = root / (stem if suffix == 0 else f"{stem}_{suffix:02d}")
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                suffix += 1
        config["paths"]["checkpoint"] = str(run_dir / "best_model.pth")
    if config["paths"]["evaluation_output"] is None:
        config["paths"]["evaluation_output"] = str(run_dir / "evaluation_results")
    return run_dir


def resolve_checkpoint(config: dict[str, Any]) -> Path:
    """Resolve explicit checkpoint or newest dated run with a best checkpoint."""
    explicit = config["paths"].get("checkpoint")
    if explicit:
        path = Path(explicit)
    else:
        candidates = sorted((Path(config["output_dir"]) / "camil").glob("*/best_model.pth"),
                            key=lambda item: item.parent.name, reverse=True)
        if not candidates:
            raise FileNotFoundError("No CAMIL checkpoint found. Train first or set paths.checkpoint.")
        path = candidates[0]
    if not path.is_file():
        raise FileNotFoundError(f"CAMIL checkpoint does not exist: {path}")
    return path


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    """Copy only serializable public configuration fields into artifacts."""
    return {key: copy.deepcopy(value) for key, value in config.items() if not key.startswith("_")}
