"""Evaluate a trained PANTHER checkpoint and write CLAM-style reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_extraction.scales import check_magnification

from .config_loader import load_config, resolve_evaluation_run
from .metrics import classification_metrics
from .panther_dataset import build_datasets, class_counts, load_split_manifest
from .panther_model import LinearClassifier
from .train_panther import (
    MODEL_SCHEMA,
    component_embedding_paths,
    compose_slide_embeddings,
    resolve_device,
    seed_everything,
)


@torch.no_grad()
def evaluate_arrays(
    model: LinearClassifier,
    representations: torch.Tensor,
    labels: torch.Tensor,
    class_names: Sequence[str],
    device: torch.device,
    batch_size: int,
    bag_level: str = "slide",
) -> tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    loader = DataLoader(
        TensorDataset(representations, labels), batch_size=batch_size, shuffle=False
    )
    probabilities = []
    labels_all = []
    loss_total = 0.0
    for features, target in loader:
        features = features.to(device)
        target = target.to(device)
        logits = model(features)
        loss_total += float(nn.functional.cross_entropy(logits, target)) * len(target)
        probabilities.append(torch.softmax(logits, dim=1).cpu())
        labels_all.extend(target.cpu().tolist())
    probability_array = torch.cat(probabilities).numpy()
    metrics = classification_metrics(labels_all, probability_array, class_names)
    metrics["loss"] = loss_total / len(labels_all)
    metrics["num_bags"] = len(labels_all)
    metrics[f"num_{bag_level}s"] = len(labels_all)
    return metrics, probability_array


def save_split_results(
    bag_level: str,
    split: str,
    metrics: Mapping[str, Any],
    probabilities: np.ndarray,
    cache: Mapping[str, Any],
    class_names: Sequence[str],
    output_dir: Path,
    dpi: int,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{bag_level}_{split}_evaluation.json"
    predictions_csv = output_dir / f"{bag_level}_{split}_predictions.csv"
    predictions_json = output_dir / f"{bag_level}_{split}_predictions.json"
    matrix_path = output_dir / f"{bag_level}_{split}_confusion_matrix.png"

    summary = dict(metrics)
    predictions = list(summary.pop("predictions"))
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    rows = []
    labels = cache["labels"].tolist()
    for index, label in enumerate(labels):
        prediction = int(predictions[index])
        row: Dict[str, Any] = {
            "bag_level": bag_level,
            "bag_name": cache["bag_names"][index],
            "bag_key": cache["bag_keys"][index],
            "slide_name": cache["slide_names"][index],
            "slide_key": cache["slide_keys"][index],
            "tissue_names": json.dumps(cache["tissue_names"][index]),
            "num_tiles": int(cache["tile_counts"][index]),
            "true_label": int(label),
            "predicted_label": prediction,
            "true_class": class_names[int(label)],
            "predicted_class": class_names[prediction],
        }
        for class_index, class_name in enumerate(class_names):
            row[f"probability_{class_name}"] = float(
                probabilities[index, class_index]
            )
        rows.append(row)
    with predictions_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with predictions_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    figure, axis = plt.subplots(figsize=(10, 9))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        annot_kws={"size": 14},
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"PANTHER {bag_level}-level {split} confusion matrix")
    figure.tight_layout()
    figure.savefig(matrix_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return {
        "summary": str(summary_path),
        "predictions_csv": str(predictions_csv),
        "predictions_json": str(predictions_json),
        "confusion_matrix": str(matrix_path),
    }


def run_evaluation(config_path: str | None = None) -> Dict[str, Any]:
    runtime_config = load_config(config_path)
    run_dir = resolve_evaluation_run(runtime_config)
    checkpoint_path = Path(runtime_config["paths"]["checkpoint"])
    output_dir = Path(runtime_config["paths"]["evaluation_output"])
    print(f"Using checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_schema") != MODEL_SCHEMA:
        raise ValueError(
            f"Checkpoint schema must be '{MODEL_SCHEMA}', received "
            f"'{checkpoint.get('model_schema')}'."
        )
    checkpoint_config = checkpoint.get("config")
    class_names = checkpoint.get("class_folders")
    if not isinstance(checkpoint_config, Mapping) or not isinstance(class_names, list):
        raise ValueError("Checkpoint is missing its exact config or ordered classes.")
    check_magnification(runtime_config, checkpoint_config)
    manifest_path = run_dir / "split_manifest.json"
    saved_classes, assignments = load_split_manifest(manifest_path)
    if saved_classes != class_names:
        raise ValueError("Checkpoint classes disagree with the split manifest.")
    slide_datasets, discovered_classes, _ = build_datasets(
        checkpoint_config,
        class_folders=class_names,
        split_assignments=assignments,
        bag_level="slide",
    )
    if discovered_classes != class_names:
        raise ValueError("Current dataset class order disagrees with the checkpoint.")

    requested_levels = list(runtime_config["evaluation"]["bag_levels"])
    datasets_by_level = {"slide": slide_datasets}
    if "tissue" in requested_levels:
        tissue_datasets, tissue_classes, _ = build_datasets(
            checkpoint_config,
            class_folders=class_names,
            split_assignments=assignments,
            bag_level="tissue",
        )
        if tissue_classes != class_names:
            raise ValueError("Tissue and slide datasets disagree on class order.")
        datasets_by_level["tissue"] = tissue_datasets
    cache_paths = {
        level: component_embedding_paths(run_dir, level)
        for level in requested_levels
    }
    missing_caches = [
        path
        for level_paths in cache_paths.values()
        for path in level_paths.values()
        if not path.is_file()
    ]
    if missing_caches:
        raise FileNotFoundError(
            f"PANTHER embedding caches are missing: {missing_caches}. Re-run training."
        )
    component_embeddings = {
        level: {
            component: torch.load(path, map_location="cpu", weights_only=False)
            for component, path in level_paths.items()
        }
        for level, level_paths in cache_paths.items()
    }
    for level, level_embeddings in component_embeddings.items():
        for component, embeddings in level_embeddings.items():
            for split, dataset in datasets_by_level[level].items():
                check_magnification(checkpoint_config, embeddings[split])
                expected_keys = [
                    (
                        f"{record['slide_key']}/{record['tissues'][0]['tissue_name']}"
                        if level == "tissue"
                        else record["slide_key"]
                    )
                    for record in dataset.records
                ]
                if embeddings[split]["bag_keys"] != expected_keys:
                    raise ValueError(
                        f"{component} {level} embedding cache does not match "
                        f"the {split} manifest."
                    )

    models = checkpoint.get("models")
    output_types = checkpoint.get("output_types")
    if (
        not isinstance(models, Mapping)
        or not isinstance(output_types, list)
        or any(output_type not in models for output_type in output_types)
    ):
        raise ValueError("Checkpoint is missing its output types or trained models.")

    seed_everything(int(checkpoint_config["random_seed"]))
    device = resolve_device(runtime_config)
    requested_splits = list(runtime_config["evaluation"]["splits"])
    if (
        bool(runtime_config["evaluation"]["include_train"])
        and "train" not in requested_splits
    ):
        requested_splits.append("train")

    all_results: Dict[str, Any] = {}
    evaluation_directories: Dict[str, str] = {}
    for output_type in output_types:
        model_payload = models[output_type]
        if not isinstance(model_payload, Mapping):
            raise ValueError(f"Invalid model payload for output_type={output_type}.")
        check_magnification(checkpoint_config, model_payload)
        training_details = model_payload.get("training_details")
        if not isinstance(training_details, Mapping):
            raise ValueError(f"Missing training details for output_type={output_type}.")
        model = LinearClassifier(
            int(training_details["input_dim"]),
            len(class_names),
            bias=bool(checkpoint_config["training"]["classifier_bias"]),
        ).to(device)
        model.load_state_dict(model_payload["model_state_dict"], strict=True)
        type_output_dir = output_dir / output_type
        type_results: Dict[str, Any] = {}
        for level in requested_levels:
            embeddings = compose_slide_embeddings(
                component_embeddings[level], output_type
            )
            for split in requested_splits:
                split_cache = embeddings[split]
                metrics, probabilities = evaluate_arrays(
                    model,
                    split_cache["representations"],
                    split_cache["labels"],
                    class_names,
                    device,
                    int(checkpoint_config["training"]["batch_size"]),
                    bag_level=level,
                )
                artifacts = save_split_results(
                    level,
                    split,
                    metrics,
                    probabilities,
                    split_cache,
                    class_names,
                    type_output_dir,
                    int(runtime_config["evaluation"]["confusion_matrix_dpi"]),
                )
                printable_auc = metrics["multiclass_roc_auc"]
                auc_text = (
                    "not valid" if printable_auc is None else f"{printable_auc:.4f}"
                )
                dataset = datasets_by_level[level][split]
                print(
                    f"{output_type}/{level}/{split}: n={len(dataset)} "
                    f"{class_counts(dataset)} accuracy={metrics['accuracy']:.4f} "
                    f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
                    f"macro_f1={metrics['macro_f1']:.4f} auc={auc_text}"
                )
                compact = dict(metrics)
                compact.pop("predictions")
                type_results[f"{level}/{split}"] = {
                    **compact,
                    "artifacts": artifacts,
                }

        type_manifest = {
            "checkpoint": str(checkpoint_path),
            "magnification": checkpoint_config.get("magnification"),
            "model_schema": MODEL_SCHEMA,
            "class_folders": class_names,
            "bag_levels": requested_levels,
            "native_panther_representation": output_type,
            "results": type_results,
        }
        type_output_dir.mkdir(parents=True, exist_ok=True)
        with (
            type_output_dir / "evaluation_manifest.json"
        ).open("w", encoding="utf-8") as handle:
            json.dump(type_manifest, handle, indent=2)
        all_results[output_type] = type_results
        evaluation_directories[output_type] = str(type_output_dir)

    manifest = {
        "checkpoint": str(checkpoint_path),
        "magnification": checkpoint_config.get("magnification"),
        "model_schema": MODEL_SCHEMA,
        "class_folders": class_names,
        "bag_levels": requested_levels,
        "output_types": output_types,
        "evaluation_directories": evaluation_directories,
        "results": all_results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "evaluation_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    arguments = parser.parse_args()
    run_evaluation(arguments.config)


if __name__ == "__main__":
    main()
