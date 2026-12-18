"""Evaluate a CAMIL checkpoint with its frozen model, classes and split contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import torch

from clam.evaluate import save_level_results
from clam.losses import GeneralizedCrossEntropyLoss
from clam.train import seed_everything
from camil.config_loader import load_config, resolve_checkpoint
from camil.dataset import create_bag_dataset
from camil.model import MODEL_SCHEMA, create_model
from camil.runtime import create_loader, resolve_device, run_epoch, split_manifest
from feature_extraction.scales import check_magnification


def print_split_metrics(name: str, bag_count: int, metrics: dict[str, Any]) -> None:
    """Print aggregate evaluation metrics for one bag-level split.

    Args:
        name (str): Combined bag level and split label, such as ``tissue_val``.
        bag_count (int): Number of evaluated bags.
        metrics (dict[str, Any]): Epoch metrics containing loss and classification scores.

    Returns:
        None: One line is written to standard output.
    """
    auc = metrics["multiclass_roc_auc"]
    auc_text = "not valid" if auc is None else f"{float(auc):.4f}"
    print(
        f"{name}: bags={bag_count} loss={metrics['loss']:.5f} "
        f"accuracy={metrics['accuracy']:.4f} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"multiclass_roc_auc={auc_text}",
        flush=True,
    )


def evaluate_checkpoint(config_path: str | None = None, checkpoint_path: str | None = None,
                        splits: tuple[str, ...] | None = None) -> dict:
    """Write per-level metrics, prediction CSV/JSON and CLAM confusion matrices.

    Only runtime loader sizes, device and evaluation controls override the saved
    config. The manifest rejects changed split membership instead of silently
    evaluating new train/test assignments after data-tree changes.
    """
    runtime = load_config(config_path)
    path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else resolve_checkpoint(runtime)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("model_schema") != MODEL_SCHEMA:
        raise ValueError(f"Checkpoint is not a {MODEL_SCHEMA} model: {path}")
    config = dict(payload["config"])
    check_magnification(runtime, config)
    for key in ("device", "num_workers", "prefetch_factor", "evaluation_batch_size",
                "slide_evaluation_batch_size"):
        config[key] = runtime[key]
    classes = payload["class_folders"]
    if len(classes) != config["num_classes"] or len(set(classes)) != len(classes):
        raise ValueError("Checkpoint class mapping does not match its model configuration.")
    seed_everything(config["random_seed"])
    device = resolve_device(config)
    model = create_model(config).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    criterion = GeneralizedCrossEntropyLoss(q=config["q"], epsilon=config["epsilon"]).to(device)
    loss_weights = payload["class_weights"] if config["use_class_weighted_loss"] else None
    output_dir = Path(runtime["paths"]["evaluation_output"] or path.parent / "evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = splits if splits is not None else (
        ("train", "val", "test") if runtime["evaluation"]["include_train"] else ("val", "test"))
    if not requested or any(split not in ("train", "val", "test") for split in requested):
        raise ValueError("Evaluation splits must be train, val or test.")
    levels = [config["bag_level"]]
    supplementary = runtime["evaluation"]["supplementary_bag_level"]
    if supplementary and supplementary not in levels:
        levels.append(supplementary)
    results = {}
    for split in requested:
        primary = create_bag_dataset(config, split, classes)
        if split_manifest(primary) != payload["split_manifest"][split]:
            raise ValueError(f"The {split} data membership differs from the saved checkpoint manifest.")
        for level in levels:
            dataset = primary if level == config["bag_level"] else create_bag_dataset(
                config, split, classes, bag_level=level)
            name = f"{level}_{split}"
            if not len(dataset):
                results[name] = {"skipped": "empty split"}
                continue
            loader = create_loader(dataset, config, batch_size=config[
                "slide_evaluation_batch_size" if level == "slide" else "evaluation_batch_size"])
            metrics = run_epoch(model, loader, criterion, device, loss_weights=loss_weights)
            artifacts = save_level_results(metrics, classes, str(output_dir), level, split)
            summary_path = Path(artifacts["summary"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.update(loss=metrics["loss"], checkpoint=str(path),
                           magnification=config.get("magnification"),
                           checkpoint_epoch=payload["epoch"], bag_level=level, split=split)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            results[name] = {**summary, "artifacts": artifacts}
            print_split_metrics(name, len(dataset), metrics)
    return results


def main() -> None:
    """Evaluate the configured checkpoint without dumping JSON to stdout.

    Args:
        None: This entry point reads ``--config`` and ``--checkpoint``.

    Returns:
        None: Metrics are printed and artifacts are written to disk.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to CAMIL YAML configuration")
    parser.add_argument("--checkpoint", default=None, help="Explicit saved model path")
    args = parser.parse_args()
    evaluate_checkpoint(args.config, args.checkpoint)


if __name__ == "__main__":
    main()
