"""Shared CAMIL loaders, metrics, and epoch execution."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             roc_auc_score)
from torch.utils.data import DataLoader, WeightedRandomSampler

from clam.train import compute_sample_weights, seed_worker
from .dataset import WSIBagDataset, collate_fn

METRIC_KEYS = ("loss", "accuracy", "balanced_accuracy", "macro_f1")


def resolve_device(config: dict[str, Any]) -> torch.device:
    """Select an explicitly requested device or the available default."""
    name = config.get("device", "auto")
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def create_loader(dataset: WSIBagDataset, config: dict[str, Any], training=False,
                  class_weights=None, batch_size=None) -> DataLoader:
    """Match CLAM generator/worker seeding and optional weighted bag draws."""
    generator = torch.Generator().manual_seed(config["random_seed"])
    sampler = None
    if training and config["use_weighted_sampler"]:
        weights = compute_sample_weights(dataset, class_weights)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    workers = config["num_workers"]
    arguments = dict(batch_size=batch_size or config["batch_size"],
                     shuffle=training and sampler is None, sampler=sampler,
                     collate_fn=collate_fn, num_workers=workers,
                     worker_init_fn=seed_worker, generator=generator,
                     persistent_workers=False, pin_memory=torch.cuda.is_available())
    if workers:
        arguments["prefetch_factor"] = config["prefetch_factor"]
    return DataLoader(dataset, **arguments)


def split_manifest(dataset: WSIBagDataset) -> list[dict[str, Any]]:
    """Record split membership and tissue sources without loading feature tensors."""
    root = Path(dataset.data_root)
    return [{"slide_key": dataset._bags[index]["slide_key"],
             "tissues": [str(Path(tissue["feature_path"]).relative_to(root))
                         for tissue in dataset._bags[index]["tissues"]]}
            for index in dataset.indices]


def classification_metrics(labels, predictions, probabilities, class_names) -> dict[str, Any]:
    """Return fixed-class reports and AUC only when every class is represented."""
    fixed = list(range(len(class_names)))
    auc = None
    if set(labels) == set(fixed):
        scores = np.asarray(probabilities)
        auc = float(roc_auc_score(labels, scores[:, 1]) if len(fixed) == 2
                    else roc_auc_score(labels, scores, labels=fixed,
                                       average="macro", multi_class="ovr"))
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, labels=fixed,
                                       average="macro", zero_division=0)),
            "multiclass_roc_auc": auc,
            "classification_report": classification_report(
                labels, predictions, labels=fixed, target_names=list(class_names),
                output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=fixed),
            "labels": labels, "predictions": predictions, "probabilities": probabilities}


def run_epoch(model, loader, criterion, device, optimizer=None,
              accumulation_steps=1, loss_weights=None) -> dict[str, Any]:
    """Process bags sequentially and normalize gradients over each actual window.

    The final short batch/window has its own denominator. Optional class weights
    use the same weighted-mean reduction as CLAM over the entire update window.
    Only one bag's computation graph is retained at a time.
    """
    if len(loader.dataset) == 0:
        raise ValueError("Cannot run CAMIL on an empty dataset split.")
    training = optimizer is not None
    model.train(training)
    labels, predictions, probabilities, slides, tissues = [], [], [], [], []
    total_loss = total_weight = 0.0
    iterator = iter(loader)
    while True:
        window = list(islice(iterator, accumulation_steps if training else 1))
        if not window:
            break
        samples = [sample for batch in window for sample in batch]
        weights = [float(loss_weights[sample["label"]]) if loss_weights is not None else 1.0
                   for sample in samples]
        denominator = sum(weights)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            for sample, weight in zip(samples, weights):
                output = model(sample["features"].to(device),
                               sample["edge_index"].to(device), sample["edge_weight"].to(device))
                target = torch.tensor([sample["label"]], dtype=torch.long, device=device)
                loss = criterion(output["logits"], target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite CAMIL loss for {sample['slide_name']}.")
                if training:
                    (loss * weight / denominator).backward()
                total_loss += float(loss.detach()) * weight
                total_weight += weight
                labels.append(sample["label"])
                predictions.append(int(output["predictions"].item()))
                probabilities.append(output["probabilities"].detach().cpu()[0].tolist())
                slides.append(sample["slide_name"])
                tissues.append(sample["tissue_name"])
        if training:
            optimizer.step()
    metrics = classification_metrics(labels, predictions, probabilities, loader.dataset.class_folders)
    metrics.update(loss=total_loss / total_weight, slide_names=slides, tissue_names=tissues)
    return metrics
