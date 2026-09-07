"""Train CAMIL on existing tile features: python -m camil.train --config PATH."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from clam.losses import GeneralizedCrossEntropyLoss
from clam.train import compute_class_weights, seed_everything
from camil.config_loader import allocate_training_run, load_config, public_config
from camil.dataset import create_bag_dataset
from camil.model import MODEL_SCHEMA, create_model
from camil.runtime import (METRIC_KEYS, create_loader, resolve_device, run_epoch,
                           split_manifest)


def plot_history(history, path: Path, best_epoch: int, bag_level: str) -> None:
    """Write CLAM-style loss and classification curves with a best-epoch marker."""
    figure, axes = plt.subplots(len(METRIC_KEYS), 1, figsize=(10, 14), sharex=True)
    for axis, metric in zip(axes, METRIC_KEYS):
        for split, values in history.items():
            label = f"{split}_{bag_level}" if split in ("train", "val") else split
            axis.plot(range(1, len(values[metric]) + 1), values[metric], label=label)
        axis.axvline(best_epoch, color="red", linestyle="--", label="best")
        axis.set_ylabel(metric)
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("epoch")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def train(config_path: str | None = None) -> dict[str, str]:
    """Train with validation selection; save best/final models and diagnostic plots."""
    config = load_config(config_path)
    seed_everything(config["random_seed"])
    device = resolve_device(config)
    datasets = {split: create_bag_dataset(config, split) for split in ("train", "val", "test")}
    training = datasets["train"]
    if training.num_classes != config["num_classes"]:
        raise ValueError(f"num_classes={config['num_classes']} does not match folders {training.class_folders}.")
    if not len(training) or not len(datasets["val"]):
        raise ValueError("Training and validation splits must contain bags.")
    class_weights = compute_class_weights(training)
    loss_weights = class_weights if config["use_class_weighted_loss"] else None
    manifest = {split: split_manifest(dataset) for split, dataset in datasets.items()}
    validation = {"val": datasets["val"]}
    supplementary = config["evaluation"]["supplementary_bag_level"]
    if config["best_checkpoint_metric"] == "slide_balanced_accuracy":
        supplementary = "slide"
    if supplementary and supplementary != config["bag_level"]:
        validation[f"val_{supplementary}"] = create_bag_dataset(
            config, "val", training.class_folders, bag_level=supplementary)
    train_loader = create_loader(training, config, True, class_weights)
    val_loaders = {name: create_loader(dataset, config, batch_size=config[
        "slide_evaluation_batch_size" if dataset.bag_level == "slide" else "validation_batch_size"])
        for name, dataset in validation.items()}
    model = create_model(config).to(device)
    criterion = GeneralizedCrossEntropyLoss(q=config["q"], epsilon=config["epsilon"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr_cls"],
                                 weight_decay=config["weight_decay_cls"], eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=config["lr_scheduler_factor_cls"],
        patience=config["lr_scheduler_patience_cls"], mode="min")
    run_dir = allocate_training_run(config)
    best_path = Path(config["paths"]["checkpoint"])
    final_path = run_dir / "final_model.pth"
    if best_path == final_path:
        raise ValueError("paths.checkpoint must not name final_model.pth.")
    frozen = public_config(config)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    (run_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    history = {split: {key: [] for key in METRIC_KEYS} for split in ("train", *validation)}
    metric_name = config["best_checkpoint_metric"]
    metric_key = "balanced_accuracy" if metric_name == "slide_balanced_accuracy" else metric_name
    selection_split = ("val_slide" if metric_name == "slide_balanced_accuracy"
                       and config["bag_level"] != "slide" else "val")
    maximize = metric_key != "loss"
    best_value = -float("inf") if maximize else float("inf")
    best_epoch = stale = 0
    best_metadata = {}

    def checkpoint(epoch, kind):
        return {"model_schema": MODEL_SCHEMA, "checkpoint_type": kind, "epoch": epoch,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "config": frozen,
                "class_folders": training.class_folders, "bag_level": config["bag_level"],
                "class_weights": class_weights, "split_manifest": manifest,
                "history": history, "best_metric": best_metadata}

    print(f"CAMIL on {device}; classes={training.class_folders}; "
          f"bags={ {key: len(value) for key, value in datasets.items()} }; run={run_dir}", flush=True)
    for epoch_index in range(config["epochs"]):
        epoch = epoch_index + 1
        training.set_epoch(epoch_index)
        metrics = {"train": run_epoch(model, train_loader, criterion, device, optimizer,
                                      config["gradient_accumulation_steps"], loss_weights)}
        metrics.update({name: run_epoch(model, loader, criterion, device, loss_weights=loss_weights)
                        for name, loader in val_loaders.items()})
        scheduler.step(metrics["val"]["loss"])
        for split, result in metrics.items():
            for key in METRIC_KEYS:
                history[split][key].append(result[key])
        current = metrics[selection_split][metric_key]
        improved = current > best_value if maximize else current < best_value
        if improved:
            best_value, best_epoch, stale = current, epoch, 0
            best_metadata = {"name": metric_name, "value": current, "epoch": epoch,
                             "split": selection_split, "mode": "max" if maximize else "min"}
            torch.save(checkpoint(epoch, "best"), best_path)
        elif epoch > config["min_epochs_before_early_stopping"]:
            stale += 1
        train_metrics = metrics["train"]
        val_metrics = metrics["val"]
        print(
            f"epoch = {epoch} | "
            f"loss = {train_metrics['loss']:.5f}, {val_metrics['loss']:.5f} | "
            f"acc = {train_metrics['accuracy']:.4f}, {val_metrics['accuracy']:.4f} | "
            f"bal_acc = {train_metrics['balanced_accuracy']:.4f}, "
            f"{val_metrics['balanced_accuracy']:.4f} | "
            f"macro_f1 = {train_metrics['macro_f1']:.4f}, {val_metrics['macro_f1']:.4f} | "
            f"best_epoch = {best_epoch}",
            flush=True,
        )
        if stale >= config["patience"]:
            break
    torch.save(checkpoint(epoch, "final"), final_path)
    history_path = run_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, run_dir / "training_history.png", best_epoch, config["bag_level"])
    if config["evaluation"]["run_after_training"]:
        from camil.evaluate import evaluate_checkpoint
        evaluate_checkpoint(config_path, checkpoint_path=str(best_path))
    if config["visualization"]["run_after_training"]:
        from camil.visualize_attention import visualize_checkpoint
        visualize_checkpoint(config_path, checkpoint_path=str(best_path))
    return {"best_checkpoint": str(best_path), "final_checkpoint": str(final_path),
            "history": str(history_path), "run_dir": str(run_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to CAMIL YAML configuration")
    args = parser.parse_args()
    print(json.dumps(train(args.config), indent=2))


if __name__ == "__main__":
    main()
