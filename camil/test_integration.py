"""Data-independent CAMIL forward/backward smoke check."""

import torch

from camil.dataset import build_neighbor_graph
from camil.model import CAMIL


def test_synthetic_camil_integration():
    torch.manual_seed(17)
    model = CAMIL(input_dim=4, num_classes=3, hidden_dim=8, heads=2,
                  dim_head=4, attention_dim=4, neighbor_attention_dim=4,
                  num_landmarks=4, residual_kernel=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for count in (1, 7):
        features = torch.randn(count, 4)
        graph = build_neighbor_graph(features, torch.randn(count, 2))
        output = model(features, *graph)
        loss = torch.nn.functional.cross_entropy(output["logits"], torch.tensor([2]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
        assert output["probabilities"].shape == (1, 3)


if __name__ == "__main__":
    test_synthetic_camil_integration()
    print("CAMIL integration passed")
