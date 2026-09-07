"""CLAM sampling plus sparse CAMIL spatial/feature-similarity graphs."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from clam.dataset import WSIBagDataset as ClamBagDataset


def build_neighbor_graph(features: torch.Tensor, coordinates: torch.Tensor,
                         tissue_indices: torch.Tensor | None = None,
                         candidate_neighbors: int = 16, neighbors: int = 8,
                         graph_scope: str = "tissue") -> tuple[torch.Tensor, torch.Tensor]:
    """Select spatial neighbors, then weight edges as in the upstream loader.

    Counts include self. Normalize cosine distances over all non-self candidate
    neighbors, exponentiate their negatives, assign self the maximum similarity,
    and retain the first ``neighbors`` edges. Ties use the original tile order.
    Graphs are built after deterministic tile sampling, without dense N x N data.
    """
    if not 1 <= neighbors <= candidate_neighbors:
        raise ValueError("Require 1 <= neighbors <= candidate_neighbors.")
    if graph_scope not in ("tissue", "slide"):
        raise ValueError("graph_scope must be tissue or slide.")
    if features.ndim != 2 or len(features) == 0 or coordinates.shape != (len(features), 2):
        raise ValueError("Expected nonempty [N,D] features and aligned [N,2] coordinates.")
    if not torch.isfinite(features).all() or not torch.isfinite(coordinates).all():
        raise ValueError("Graph features and coordinates must be finite.")
    if tissue_indices is not None and tissue_indices.shape != (len(features),):
        raise ValueError("tissue_indices must have shape [N].")
    coords = coordinates.detach().cpu().double().numpy()
    cpu_features = features.detach().cpu().float()
    normalized = F.normalize(cpu_features, dim=-1)
    zero_features = cpu_features.norm(dim=-1) == 0
    groups = (tissue_indices.detach().cpu().numpy() if graph_scope == "tissue"
              and tissue_indices is not None else np.zeros(len(features), dtype=np.int64))
    edge_parts, weight_parts = [], []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        points = coords[members]
        count = min(candidate_neighbors, len(members))
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=count, workers=1)
        radii = distances if count == 1 else distances[:, -1]
        nearest = []
        for row, radius in enumerate(radii):
            # Include all boundary ties, then resolve by index; force self first
            # even when distinct tiles happen to share identical coordinates.
            candidates = np.asarray(tree.query_ball_point(
                points[row], np.nextafter(radius, np.inf)
            ), dtype=np.int64)
            candidates = candidates[candidates != row]
            squared = ((points[candidates] - points[row]) ** 2).sum(-1)
            ordered = candidates[np.lexsort((candidates, squared))]
            nearest.append(np.concatenate(([row], ordered[:count - 1])))
        indices = torch.from_numpy(members[np.asarray(nearest)])
        keep = min(neighbors, count)
        # Bound feature-gather memory even for very large slide bags.
        for start in range(0, len(members), 512):
            selected = indices[start:start + 512]
            source = torch.from_numpy(members[start:start + 512])
            if count == 1:
                weights = torch.ones((len(source), 1))
            else:
                cosine = (1 - (normalized[source, None] * normalized[selected[:, 1:]]).sum(-1)).clamp(0, 2)
                # scipy cosine distance yields NaN for zero vectors; upstream
                # nan_to_num turns those distances into zero before normalizing.
                zero = zero_features[source, None] | zero_features[selected[:, 1:]]
                cosine = cosine.masked_fill(zero, 0)
                similarities = torch.exp(-F.normalize(cosine, dim=1))
                weights = torch.cat((similarities.amax(1, keepdim=True), similarities), dim=1)
            edge_parts.append(torch.stack((
                source[:, None].expand(-1, keep).reshape(-1), selected[:, :keep].reshape(-1)
            )))
            weight_parts.append(weights[:, :keep].reshape(-1))
    return torch.cat(edge_parts, dim=1), torch.cat(weight_parts)


class WSIBagDataset(ClamBagDataset):
    """Use the exact CLAM bag contract, adding a graph without consuming RNG."""

    def __init__(self, *args, candidate_neighbors=16, neighbors=8,
                 graph_scope="tissue", **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_neighbors = candidate_neighbors
        self.neighbors = neighbors
        self.graph_scope = graph_scope

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        sample["edge_index"], sample["edge_weight"] = build_neighbor_graph(
            sample["features"], sample["coordinates"], sample["tissue_indices"],
            self.candidate_neighbors, self.neighbors, self.graph_scope,
        )
        return sample


def create_bag_dataset(config: Mapping[str, Any], split: str,
                       class_folders: Sequence[str] | None = None,
                       **overrides: Any) -> WSIBagDataset:
    """Create a split with the same discovery, cap, normalization and seed as CLAM."""
    arguments = {key: config[key] for key in (
        "data_root", "train_ratio", "val_ratio", "test_ratio", "random_seed",
        "feature_file_suffix", "bag_level", "tile_sampling", "feature_normalization",
        "candidate_neighbors", "neighbors", "graph_scope",
    )}
    arguments.update(split=split, class_folders=class_folders,
                     expected_feature_dim=config["input_dim"],
                     max_tiles_per_bag=config["max_tiles_per_bag"].get(split))
    arguments.update(overrides)
    return WSIBagDataset(**arguments)


def collate_fn(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep variable-length graphs separate; avoid padding whole slide bags."""
    return samples
