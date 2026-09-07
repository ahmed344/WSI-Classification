"""PyTorch port of the active ICLR_CAMIL TensorFlow computation graph.

Reference: olgarithmics/ICLR_CAMIL at 5f8ef577e040293794d0f695ceb810f890c5e9f7.
See README.md for source/paper differences and the feature-width adaptation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

MODEL_SCHEMA = "camil_pytorch_v1"


def iterative_pinv(matrix: torch.Tensor, iterations: int = 6) -> torch.Tensor:
    """Approximate the Moore–Penrose inverse using the reference iteration."""
    absolute = matrix.abs()
    denominator = absolute.sum(-1).amax() * absolute.sum(-2).amax()
    inverse = matrix.transpose(-1, -2) / denominator.clamp_min(1e-8)
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    for _ in range(iterations):
        product = matrix @ inverse
        inverse = 0.25 * inverse @ (
            13 * identity - product @ (15 * identity - product @ (7 * identity - product))
        )
    return inverse


class NystromAttention(nn.Module):
    """Landmark attention, including the upstream channels-last residual layout."""

    def __init__(self, dim=512, heads=8, dim_head=64, num_landmarks=256,
                 pinv_iterations=6, residual=True, residual_kernel=33, dropout=0.0):
        super().__init__()
        if min(dim, heads, dim_head, num_landmarks, pinv_iterations, residual_kernel) < 1:
            raise ValueError("Nyström dimensions and iteration counts must be positive.")
        if residual_kernel % 2 != 1 or (residual and dim_head % heads):
            raise ValueError("Residual kernel must be odd and dim_head divisible by heads.")
        self.heads = heads
        self.dim_head = dim_head
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))
        # The upstream Conv2D receives [B,H,N,D] as channels-last: it convolves
        # across H, with D channels grouped by H. Preserve this unusual layout.
        self.residual_conv = (
            nn.Conv2d(dim_head, dim_head, (residual_kernel, 1),
                      padding=(residual_kernel // 2, 0), groups=heads, bias=False)
            if residual else None
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Transform one unpadded [N,D] bag; retain reference left-zero padding."""
        count = features.shape[0]
        padding = (-count) % self.num_landmarks
        padded = F.pad(features, (0, 0, padding, 0))
        qkv = self.to_qkv(padded).reshape(-1, 3, self.heads, self.dim_head)
        query, key, value = qkv.permute(1, 2, 0, 3).unbind(0)
        query = query * self.dim_head ** -0.5
        group_size = padded.shape[0] // self.num_landmarks
        query_landmarks = query.reshape(
            self.heads, self.num_landmarks, group_size, self.dim_head
        ).mean(2)
        key_landmarks = key.reshape(
            self.heads, self.num_landmarks, group_size, self.dim_head
        ).mean(2)
        attention1 = (query @ key_landmarks.transpose(-1, -2)).softmax(-1)
        attention2 = (query_landmarks @ key_landmarks.transpose(-1, -2)).softmax(-1)
        attention3 = (query_landmarks @ key.transpose(-1, -2)).softmax(-1)
        output = (attention1 @ iterative_pinv(attention2, self.pinv_iterations)) @ (
            attention3 @ value
        )
        if self.residual_conv is not None:
            residual = self.residual_conv(value.permute(2, 0, 1).unsqueeze(0))
            output = output + residual.squeeze(0).permute(1, 2, 0)
        output = output.transpose(0, 1).reshape(padded.shape[0], -1)
        return self.to_out(output)[-count:]


class CAMIL(nn.Module):
    """Global/local context fusion followed by gated attention MIL pooling."""

    def __init__(self, input_dim=512, num_classes=2, hidden_dim=512,
                 attention_dim=128, neighbor_attention_dim=256, heads=8,
                 dim_head=64, num_landmarks=256, pinv_iterations=6,
                 residual=True, residual_kernel=33, dropout=0.0):
        super().__init__()
        if min(input_dim, hidden_dim, attention_dim, neighbor_attention_dim) < 1:
            raise ValueError("Feature and attention dimensions must be positive.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        self.input_dim = input_dim
        self.num_classes = num_classes
        # Upstream expects 512-wide features; only other widths need adaptation.
        self.input_projection = (
            nn.Identity() if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)
        )
        self.global_attention = NystromAttention(
            hidden_dim, heads, dim_head, num_landmarks, pinv_iterations,
            residual, residual_kernel, dropout,
        )
        self.query = nn.Linear(hidden_dim, neighbor_attention_dim, bias=False)
        self.key = nn.Linear(hidden_dim, neighbor_attention_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.attention_v = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.attention_u = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.attention_w = nn.Linear(attention_dim, 1, bias=False)
        # A single logit reproduces upstream sigmoid binary classification.
        self.classifier = nn.Linear(hidden_dim, 1 if num_classes == 2 else num_classes)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor, *,
                return_tile_features: bool = False) -> dict[str, torch.Tensor]:
        """Classify one nonempty [N,D] bag and its directed weighted graph.

        Edges have shape [2,E], with query/source rows first. Sparse evaluation
        computes exactly the weighted row sums of upstream dense QK attention.
        Optionally expose fused tile features for classifier evidence diagnostics;
        this adds no parameters and does not change predictions.
        """
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != self.input_dim:
            raise ValueError("features must be a nonempty [N,input_dim] tensor.")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
            raise ValueError("edge_index must be a long tensor shaped [2,E].")
        if edge_weight.ndim != 1 or edge_weight.numel() != edge_index.shape[1]:
            raise ValueError("edge_weight must have one value per edge.")
        if edge_index.numel() == 0 or edge_index.min() < 0 or edge_index.max() >= len(features):
            raise ValueError("Graph edges must index this bag and must not be empty.")
        dense = self.input_projection(features)
        global_context = dense + self.global_attention(dense)
        query, key = self.query(global_context), self.key(global_context)
        source, target = edge_index
        scores = (query[source] * key[target]).sum(-1) / math.sqrt(query.shape[-1])
        raw = torch.zeros(len(features), dtype=features.dtype, device=features.device)
        # Edge-wise accumulation avoids an N x N attention allocation.
        # CPU/GPU reduction can still differ numerically; sampling is identical.
        raw = raw.index_add(0, source, scores * edge_weight)
        alpha = raw.softmax(0)
        local_context = alpha[:, None] * self.value(dense)
        gate = torch.sigmoid(-local_context).square()
        fused = 2 * local_context * gate + 2 * global_context * (1 - gate)
        mil_scores = self.attention_w(
            self.attention_v(fused).tanh() * self.attention_u(fused).sigmoid()
        ).squeeze(-1)
        attention = mil_scores.softmax(0)
        embedding = (attention[:, None] * fused).sum(0, keepdim=True)
        logits = self.classifier(embedding)
        if self.num_classes == 2:
            # softmax([0,z]) == [1-sigmoid(z), sigmoid(z)], enabling shared CE.
            logits = torch.cat((torch.zeros_like(logits), logits), dim=-1)
        probabilities = logits.softmax(-1)
        output = {"logits": logits, "probabilities": probabilities,
                "predictions": probabilities.argmax(-1), "embedding": embedding,
                "attention_weights": attention, "neighbor_attention": alpha,
                "neighbor_scores": raw}
        if return_tile_features:
            output["tile_features"] = fused
        return output


def create_model(config: Mapping[str, Any]) -> CAMIL:
    """Construct CAMIL from the saved architecture contract."""
    keys = ("input_dim", "num_classes", "hidden_dim", "attention_dim",
            "neighbor_attention_dim", "heads", "dim_head", "num_landmarks",
            "pinv_iterations", "residual", "residual_kernel", "dropout")
    return CAMIL(**{key: config[key] for key in keys})
