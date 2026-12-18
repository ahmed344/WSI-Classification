"""Render checkpoint CAMIL attention: python -m camil.visualize_attention."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import torch

from clam.train import seed_everything
from clam.visualize_attention import (add_attention_colorbar, draw_attention,
                                      draw_evidence, evidence_color_limit,
                                      find_tissue_image,
                                      prediction_highlight_bbox, safe_filename,
                                      tile_vertices, true_class_outline_bbox,
                                      validate_aligned_bag)
from camil.config_loader import load_config, resolve_checkpoint, validate_visualization
from camil.dataset import create_bag_dataset
from camil.model import MODEL_SCHEMA, create_model
from camil.runtime import create_loader, resolve_device, split_manifest
from feature_extraction.geometry import resolve_geometry
from feature_extraction.scales import check_magnification
from feature_extraction.heatmap import configure_spatial_axis, draw_tissue_thumbnail


ATTENTION_COLORBAR_LABELS = {"MIL attention": "k_alpha", "Neighbor attention": "alpha"}


def select_samples(datasets: dict, samples: list[str] | None, max_bags: int | None) -> None:
    """Filter bag metadata only, checking selectors across all requested splits.

    Tissue selectors keep the entire slide bag for inference. Unknown selectors
    fail before output is written; caps apply in deterministic dataset order.
    """
    requested = None if samples is None else set(samples)
    found = set()
    selected = {}
    for split, dataset in datasets.items():
        selected[split] = []
        for index in dataset.indices:
            bag = dataset._bags[index]
            identifiers = {bag["slide_key"]} | {
                f"{bag['slide_key']}/{tissue['tissue_name']}" for tissue in bag["tissues"]}
            matches = identifiers if requested is None else identifiers & requested
            found.update(matches)
            if matches:
                selected[split].append(index)
    if requested is not None and requested - found:
        raise ValueError(f"Samples not found in requested splits: {sorted(requested - found)}")
    for split, dataset in datasets.items():
        dataset.indices = selected[split][:max_bags]


def save_attention_figure(*, maps: np.ndarray, names: list[str], coordinates: np.ndarray,
                          image_path: Path | None, output_path: Path, title: str,
                          tile_size: int, thumbnail_size: int, dpi: int) -> None:
    """Use CLAM/LR coordinate rectangles and thumbnail layout for shared CAMIL scores."""
    figure, axes = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 4))
    try:
        dimensions = draw_tissue_thumbnail(axes[0], image_path, thumbnail_size)
        axes[0].set_title("Original", pad=14)
        for axis, scores, name in zip(axes[1:], maps, names):
            draw_attention(axis, coordinates, scores, tile_size, dimensions)
            axis.set_title(name, pad=14)
            add_attention_colorbar(figure, axis, scores,
                                   label=ATTENTION_COLORBAR_LABELS.get(name))
        figure.suptitle(title, fontsize=11)
        figure.tight_layout()
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(figure)


def compute_tile_evidence(model, output: dict, target: str) -> dict[str, torch.Tensor]:
    """Decompose the linear classifier over context-aware tiles, keeping bias separate.

    For fused tile h_i and MIL weight a_i, evidence is a_i * (w_c @ h_i).
    Centering subtracts the mean classifier row/bias over ALL classes, so sums
    reconstruct z_c - mean(z) and preserve softmax probabilities. Binary CAMIL's
    implicit zero class is expanded before centering. These are contributions
    from contextual representations, not causal effects of removing input tiles.
    """
    if target not in ("logit", "centered_logit"):
        raise ValueError("Evidence target must be logit or centered_logit.")
    features, attention = output["tile_features"], output["attention_weights"]
    # CUDA TF32 can round the tile GEMM differently from the classifier's
    # pooled GEMV. Evaluate the diagnostic in float64 without changing global
    # matmul settings or the original model predictions. Center in float64 too.
    weight, bias = model.classifier.weight.double(), model.classifier.bias.double()
    logits = output["logits"].squeeze(0).double()
    if features.ndim != 2 or not len(features) or attention.shape != (len(features),):
        raise ValueError("Evidence features and attention are not aligned.")
    if model.num_classes == 2:
        weight = torch.cat((torch.zeros_like(weight), weight), dim=0)
        bias = torch.cat((torch.zeros_like(bias), bias))
    if target == "centered_logit":
        weight = weight - weight.mean(dim=0, keepdim=True)
        bias = bias - bias.mean()
        logits = logits - logits.mean()
    # Chunk conversion bounds the extra N x D float64 workspace for large bags.
    # Autocast must not lower diagnostic precision if called inside an AMP scope.
    with torch.autocast(device_type=features.device.type, enabled=False):
        chunks = []
        for start in range(0, len(features), 4096):
            tile_scores = features[start:start + 4096].double() @ weight.T
            chunks.append(tile_scores.T * attention[start:start + 4096].double().unsqueeze(0))
        evidence = torch.cat(chunks, dim=1)
    reconstructed = evidence.sum(dim=1) + bias
    error = (reconstructed - logits).abs()
    if not all(torch.isfinite(value).all() for value in (evidence, bias, logits, error)):
        raise ValueError("CAMIL evidence and target scores must be finite.")
    # Separate GEMMs/reduction order introduce rounding; allow for cancellation
    # according to total absolute contributions, rather than altering the scores.
    tolerance = 1e-5 + 1e-4 * (evidence.abs().sum(dim=1) + bias.abs())
    if bool((error > tolerance).any()):
        raise ValueError(
            "CAMIL tile evidence failed to reconstruct classifier scores: "
            f"max error={error.max().item():.6g}, "
            f"max error/tolerance={(error / tolerance).max().item():.6g}."
        )
    return {"class_evidence": evidence, "classifier_bias": bias,
            "target_scores": logits, "reconstruction_error": error}


def save_attention_evidence_figure(*, maps: np.ndarray, names: list[str],
                                   evidence: np.ndarray, attribution: np.ndarray,
                                   classes: list[str], probabilities: list[float],
                                   predicted_class: str, true_class: str,
                                   coordinates: np.ndarray, image_path: Path | None,
                                   output_path: Path, title: str, target: str,
                                   target_scores: np.ndarray, biases: np.ndarray,
                                   color_limit: float, tile_size: int,
                                   thumbnail_size: int, dpi: int) -> None:
    """Save attention and all-class L1 attribution above shared-scale evidence."""
    columns = max(len(names) + 2, len(classes))
    figure = plt.figure(figsize=(4 * columns + 0.6, 8.5))
    try:
        rows = figure.add_gridspec(2, 1, hspace=0.38)
        top = rows[0].subgridspec(1, len(names) + 2, wspace=0.32)
        original_axis = figure.add_subplot(top[0, 0])
        dimensions = draw_tissue_thumbnail(original_axis, image_path, thumbnail_size)
        original_axis.set_title("Original", pad=14)
        for index, (scores, name) in enumerate(zip(maps, names), start=1):
            axis = figure.add_subplot(top[0, index])
            draw_attention(axis, coordinates, scores, tile_size, dimensions)
            axis.set_title(name, pad=14)
            add_attention_colorbar(figure, axis, scores,
                                   label=ATTENTION_COLORBAR_LABELS.get(name))

        attribution_axis = figure.add_subplot(top[0, -1])
        attribution_limit = evidence_color_limit(attribution)
        normalization = plt.Normalize(0, attribution_limit)
        attribution_axis.add_collection(PolyCollection(
            tile_vertices(coordinates, tile_size), linewidths=0, edgecolors="none",
            facecolors=plt.cm.magma(normalization(attribution)), closed=True))
        configure_spatial_axis(attribution_axis, coordinates, tile_size, dimensions)
        attribution_axis.set_title("Attribution (all classes)", pad=14)
        figure.colorbar(plt.cm.ScalarMappable(norm=normalization, cmap="magma"),
                        ax=attribution_axis, orientation="vertical", pad=0.04,
                        label="Sum of absolute evidence")

        bottom = rows[1].subgridspec(1, len(classes) + 1,
                                    width_ratios=[1] * len(classes) + [0.05], wspace=0.3)
        is_correct = predicted_class == true_class
        for index, name in enumerate(classes):
            axis = figure.add_subplot(bottom[0, index])
            draw_evidence(axis, coordinates, evidence[index], tile_size, color_limit, dimensions)
            predicted = name == predicted_class
            if predicted:
                title_bbox = prediction_highlight_bbox(is_correct)
            elif name == true_class and not is_correct:
                title_bbox = true_class_outline_bbox()
            else:
                title_bbox = None
            if title_bbox is not None:
                title_bbox = {**title_bbox, "boxstyle": "square,pad=0.3"}
            axis.set_title(f"{name} ({probabilities[index]:.3f})",
                           fontweight="bold" if predicted else "normal", bbox=title_bbox, pad=14)
            axis.text(0.5, -0.08,
                      f"Bag target: {target_scores[index]:.3g} | Bias: {biases[index]:.3g}",
                      transform=axis.transAxes, ha="center", va="top", fontsize=8)
        label = "Centered logit evidence" if target == "centered_logit" else "Logit evidence"
        scalar = plt.cm.ScalarMappable(norm=plt.Normalize(-color_limit, color_limit), cmap="RdBu_r")
        figure.colorbar(scalar, cax=figure.add_subplot(bottom[0, -1]),
                        orientation="vertical", label=label)
        figure.suptitle(title, fontsize=11)
        figure.subplots_adjust(top=0.89, bottom=0.1, left=0.03, right=0.95)
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(figure)


def render_sample(model, sample: dict, device, classes: list[str], config: dict,
                  settings: dict, output_dir: Path, executor=None, *,
                  legacy_tile_offset: bool = False) -> tuple[list, list]:
    """Infer once on the intact sampled graph, then separate tissues for rendering."""
    output = model(sample["features"].to(device), sample["edge_index"].to(device),
                   sample["edge_weight"].to(device), return_tile_features=settings["evidence"])
    evidence = (compute_tile_evidence(model, output, settings["evidence_target"])
                if settings["evidence"] else None)
    if evidence is not None:
        evidence = {key: value.detach().cpu().numpy() for key, value in evidence.items()}
    evidence_classes = settings["evidence_classes"] or classes
    class_indices = [classes.index(name) for name in evidence_classes]
    scores = {key: output[key].detach().cpu() for key in (
        "attention_weights", "neighbor_attention", "neighbor_scores")}
    coordinates, tissue_indices = sample["coordinates"], sample["tissue_indices"]
    tissue_names = sample["tissue_names"]
    validate_aligned_bag(torch.stack(list(scores.values())), coordinates,
                         tissue_indices, tissue_names)
    probabilities = output["probabilities"][0].detach().cpu().tolist()
    if not np.isfinite(probabilities).all():
        raise ValueError("CAMIL produced non-finite probabilities.")
    predicted = int(output["predictions"].item())
    true_class = classes[sample["label"]]
    slide_key = sample["provenance"]["slide_key"]
    paths = sample["provenance"].get("tiles_paths")
    selectors = settings["samples"]
    keys, names = [], []
    if settings["attention_source"] in ("mil", "both"):
        keys.append("attention_weights")
        names.append("MIL attention")
    if settings["attention_source"] in ("neighbor", "both"):
        keys.append("neighbor_attention")
        names.append("Neighbor attention")
    records, futures = [], []
    for index, tissue_name in enumerate(tissue_names):
        sample_id = f"{slide_key}/{tissue_name}"
        if selectors is not None and slide_key not in selectors and sample_id not in selectors:
            continue
        mask = tissue_indices == index
        record = {"sample_id": sample_id, "slide_name": sample["slide_name"],
                  "tissue_name": tissue_name, "bag_level": config["bag_level"],
                  "true_class": true_class, "predicted_class": classes[predicted],
                  "predicted_probability": probabilities[predicted],
                  "class_probabilities": dict(zip(classes, probabilities)),
                  "num_tiles": int(mask.sum()), "bag_num_tiles": len(coordinates),
                  "provenance": sample["provenance"]}
        if not bool(mask.any()):
            record["skipped"] = "No tiles from this tissue survived the checkpoint tile cap."
            records.append(record)
            continue
        # Hash the original identifier to avoid collisions after filename sanitization
        # and to distinguish duplicate slide names in different class folders.
        stem = (f"{safe_filename(sample['slide_name'])[:60]}_"
                f"{safe_filename(tissue_name)[:60]}_{sha256(sample_id.encode()).hexdigest()[:12]}")
        image_path = find_tissue_image(config["data_root"], true_class,
                                       sample["slide_name"], tissue_name)
        output_path = output_dir / f"{stem}_attention.png"
        geometry = resolve_geometry(
            paths[index] if paths else None, settings["tile_size"],
            legacy_offset=legacy_tile_offset,
        )
        tissue_coordinates = geometry.centers(coordinates[mask].numpy())
        tissue_scores = {key: value[mask].numpy() for key, value in scores.items()}
        arguments = dict(maps=np.stack([tissue_scores[key] for key in keys]), names=names,
                         coordinates=tissue_coordinates, image_path=image_path,
                         output_path=output_path,
                         title=f"Slide: {sample['slide_name']} | Tissue: {tissue_name}",
                         tile_size=geometry.tile_size, thumbnail_size=settings["thumbnail_size"],
                         dpi=settings["dpi"])
        renderer = save_attention_figure
        record.update(heatmap_path=str(output_path),
                      tile_size=geometry.tile_size, legacy_tile_offset=geometry.legacy_offset,
                      image_path=str(image_path) if image_path else None,
                      attention_mass=float(tissue_scores["attention_weights"].sum()),
                      neighbor_attention_mass=float(tissue_scores["neighbor_attention"].sum()))
        evidence_export = {}
        if evidence is not None:
            tissue_evidence = evidence["class_evidence"][:, mask.numpy()]
            selected_evidence = tissue_evidence[class_indices]
            # Attribution includes every classifier class, even when panels are filtered.
            attribution = np.abs(tissue_evidence).sum(axis=0)
            arguments.update(
                attribution=attribution,
                evidence=selected_evidence, classes=evidence_classes,
                probabilities=[probabilities[i] for i in class_indices],
                predicted_class=classes[predicted], true_class=true_class,
                target=settings["evidence_target"],
                target_scores=evidence["target_scores"][class_indices],
                biases=evidence["classifier_bias"][class_indices],
                # All classes set the scale, even when only a subset is displayed.
                color_limit=max(evidence_color_limit(row) for row in tissue_evidence))
            renderer = save_attention_evidence_figure
            record.update(evidence_heatmap_path=str(output_path),
                          attribution_heatmap_path=str(output_path),
                          evidence_target=settings["evidence_target"],
                          evidence_by_class={name: {
                              "tissue_evidence_sum": float(tissue_evidence[i].sum()),
                              "bag_evidence_sum": float(evidence["class_evidence"][i].sum()),
                              "classifier_bias": float(evidence["classifier_bias"][i]),
                              "target_score": float(evidence["target_scores"][i]),
                              "reconstruction_error": float(evidence["reconstruction_error"][i])}
                              for name, i in zip(evidence_classes, class_indices)})
            evidence_export = {
                "class_evidence": selected_evidence,
                "attribution": attribution,
                "evidence_class_names": np.asarray(evidence_classes),
                "evidence_target": np.asarray(settings["evidence_target"]),
                "classifier_bias": evidence["classifier_bias"][class_indices],
                "bag_target_scores": evidence["target_scores"][class_indices],
                "bag_evidence_sums": evidence["class_evidence"].sum(axis=1)[class_indices],
                "reconstruction_error": evidence["reconstruction_error"][class_indices]}
        if executor is None:
            renderer(**arguments)
        else:
            futures.append(executor.submit(renderer, **arguments))
        if settings["save_tile_scores"]:
            score_path = output_dir / f"{stem}_scores.npz"
            # Keep raw bag-normalized weights: never renormalize within a tissue.
            np.savez_compressed(score_path, **tissue_scores, **evidence_export,
                                coordinates=tissue_coordinates, tile_size=geometry.tile_size,
                                legacy_tile_offset=geometry.legacy_offset,
                                tile_indices=sample["tile_indices"][mask].numpy(),
                                tissue_indices=tissue_indices[mask].numpy())
            record["tile_scores_path"] = str(score_path)
        records.append(record)
    return records, futures


def visualize_checkpoint(config_path: str | None = None, checkpoint_path: str | None = None,
                         *, splits: list[str] | None = None, samples: list[str] | None = None,
                         output_dir: str | None = None,
                         legacy_tile_offset: bool = False) -> dict[str, Any]:
    """Render a saved model with editable display controls and frozen data settings.

    Old CAMIL checkpoints need no migration. The full split manifest is checked
    before sample filtering, and train sampling uses the saved one-based epoch.
    """
    runtime = load_config(config_path)
    path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else resolve_checkpoint(runtime)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("model_schema") != MODEL_SCHEMA:
        raise ValueError(f"Checkpoint is not a {MODEL_SCHEMA} model: {path}")
    config = dict(payload["config"])
    check_magnification(runtime, config)
    classes = payload["class_folders"]
    if len(classes) != config["num_classes"] or len(set(classes)) != len(classes):
        raise ValueError("Checkpoint class mapping does not match its model configuration.")
    if payload.get("bag_level", config["bag_level"]) != config["bag_level"]:
        raise ValueError("Checkpoint bag level does not match its configuration.")
    for key in ("device", "num_workers", "prefetch_factor", "evaluation_batch_size",
                "slide_evaluation_batch_size"):
        config[key] = runtime[key]
    settings = dict(runtime["visualization"])
    if splits is not None:
        settings["splits"] = splits
    if samples is not None:
        settings["samples"] = samples
    validate_visualization(settings)
    unknown_classes = set(settings["evidence_classes"] or []) - set(classes)
    if unknown_classes:
        raise ValueError(f"Evidence classes not found in checkpoint: {sorted(unknown_classes)}")
    seed_everything(config["random_seed"])
    device = resolve_device(config)
    model = create_model(config).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    datasets = {}
    for split in settings["splits"]:
        dataset = create_bag_dataset(config, split, classes)
        if split_manifest(dataset) != payload["split_manifest"][split]:
            raise ValueError(f"The {split} data membership differs from the saved checkpoint manifest.")
        dataset.set_epoch(max(0, int(payload["epoch"]) - 1) if split == "train" else 0)
        if settings["use_all_tiles"]:
            dataset.max_tiles_per_bag = None
        datasets[split] = dataset
    select_samples(datasets, settings["samples"], settings["max_bags"])
    root = Path(output_dir or runtime["paths"]["attention_output"] or path.parent / "attention_heatmaps")
    root = root.expanduser().resolve() / path.stem
    executor = (ProcessPoolExecutor(max_workers=settings["render_workers"],
                                   mp_context=mp.get_context("spawn"))
                if settings["render_workers"] > 1 else None)
    summaries = {}
    try:
        with torch.inference_mode():
            for split, dataset in datasets.items():
                destination = root / split
                destination.mkdir(parents=True, exist_ok=True)
                records, pending = [], []
                batch_key = ("slide_evaluation_batch_size" if config["bag_level"] == "slide"
                             else "evaluation_batch_size")
                loader = create_loader(dataset, config, batch_size=config[batch_key])
                for batch in loader:
                    for sample in batch:
                        rows, futures = render_sample(model, sample, device, classes, config,
                                                      settings, destination, executor,
                                                      legacy_tile_offset=legacy_tile_offset)
                        records.extend(rows)
                        pending.extend(futures)
                    # Bound queued arrays when rendering large slide collections.
                    for future in pending:
                        future.result()
                    pending.clear()
                summary = {"checkpoint": str(path), "checkpoint_epoch": payload["epoch"],
                           "magnification": config.get("magnification"),
                           "split": split, "bag_level": config["bag_level"],
                           "class_folders": classes, "visualization": settings,
                           "num_bags": len(dataset), "results": records}
                summary_path = destination / f"attention_summary_{split}.json"
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                summaries[split] = {**summary, "summary_path": str(summary_path)}
                print(f"CAMIL {split}: {len(dataset)} bags, "
                      f"{sum('heatmap_path' in row for row in records)} heatmap figures "
                      f"({sum('evidence_heatmap_path' in row for row in records)} with evidence/attribution); "
                      f"{summary_path}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    return summaries


def main() -> None:
    """Run spatial attention visualization with optional checkpoint/sample overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"))
    parser.add_argument("--samples", nargs="*", help="Exact Class/Slide[/Tissue] IDs; empty selects none")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--legacy-tile-offset", action="store_true",
        help="Treat legacy CSV coordinates as the top-left corners read by the old extractor.",
    )
    args = parser.parse_args()
    visualize_checkpoint(args.config, args.checkpoint, splits=args.splits,
                         samples=args.samples, output_dir=args.output_dir,
                         legacy_tile_offset=args.legacy_tile_offset)


if __name__ == "__main__":
    main()
