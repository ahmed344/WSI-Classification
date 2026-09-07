"""Synthetic CAMIL sampling, numerical, training and evaluation regression tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.distance import cdist

from clam.dataset import WSIBagDataset as ClamDataset
from logistic_regression.dataset import WSIBagDataset as LogisticDataset
from camil.config_loader import allocate_training_run, load_config, resolve_checkpoint
from camil.dataset import WSIBagDataset, build_neighbor_graph, create_bag_dataset
from camil.evaluate import evaluate_checkpoint
from camil.model import CAMIL, NystromAttention, iterative_pinv
from camil.runtime import create_loader, run_epoch, split_manifest
from camil.train import train
from clam.losses import GeneralizedCrossEntropyLoss


@pytest.fixture(autouse=True)
def small_torch_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def synthetic_root(tmp_path):
    root = tmp_path / "processed"
    generator = torch.Generator().manual_seed(19)
    for class_index, name in enumerate(("Alpha", "Beta", "Gamma")):
        for slide in range(6):
            directory = root / name / f"slide_{slide:02d}"
            directory.mkdir(parents=True)
            for tissue, length in (("tissue_a", 6), ("tissue_b", 4)):
                features = torch.randn(length, 4, generator=generator) + class_index
                torch.save(features, directory / f"{tissue}_features.pt")
                with (directory / f"{tissue}_tiles.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("x", "y"))
                    writer.writerows((index * 10, index % 2 * 10) for index in range(length))
    return root


def write_config(tmp_path, root, **overrides):
    config = dict(data_root=str(root), output_dir=str(tmp_path / "results"),
                  feature_model="synthetic", feature_model_suffixes={"synthetic": "_features.pt"},
                  feature_model_input_dims={"synthetic": 4}, num_classes=3,
                  hidden_dim=8, attention_dim=4, neighbor_attention_dim=4,
                  heads=2, dim_head=4, num_landmarks=4, pinv_iterations=6,
                  residual_kernel=3, epochs=2, train_ratio=0.5, val_ratio=0.25,
                  test_ratio=0.25, batch_size=3, gradient_accumulation_steps=2,
                  num_workers=0, device="cpu", candidate_neighbors=4, neighbors=3,
                  max_tiles_per_bag={"train": 3, "val": None, "test": None})
    config.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("level", ["tissue", "slide"])
@pytest.mark.parametrize("sampling", ["random", "uniform", "first"])
@pytest.mark.parametrize("seed", [7, 42])
def test_sampling_matches_clam_and_logistic(synthetic_root, level, sampling, seed):
    split_keys = []
    for split in ("train", "val", "test"):
        args = dict(data_root=str(synthetic_root), split=split, train_ratio=0.5,
                    val_ratio=0.25, test_ratio=0.25, random_seed=seed,
                    expected_feature_dim=4, bag_level=level, max_tiles_per_bag=3,
                    tile_sampling=sampling, feature_normalization="layer_norm")
        datasets = [kind(**args) for kind in (WSIBagDataset, ClamDataset, LogisticDataset)]
        assert all(dataset.indices == datasets[0].indices for dataset in datasets)
        keys = {record["slide_key"] for record in split_manifest(datasets[0])}
        split_keys.append(keys)
        for epoch in (0, 2):
            for dataset in datasets:
                dataset.set_epoch(epoch)
            for index in range(len(datasets[0])):
                actual = datasets[0][index]
                for other in datasets[1:]:
                    expected = other[index]
                    for key in ("features", "coordinates", "tile_indices", "tissue_indices"):
                        assert torch.equal(actual[key], expected[key])
                    assert actual["provenance"] == expected["provenance"]
                    assert actual["label"] == expected["label"]
    assert not (split_keys[0] & split_keys[1] or split_keys[0] & split_keys[2]
                or split_keys[1] & split_keys[2])


def test_graph_matches_reference_dense_formula():
    torch.manual_seed(2)
    features = torch.randn(20, 7)
    coordinates = torch.randn(20, 2)
    edges, weights = build_neighbor_graph(features, coordinates, graph_scope="slide")
    distances = cdist(coordinates.numpy(), coordinates.numpy())
    nearest = np.argsort(distances, axis=1)[:, :16]
    cosine = cdist(features.numpy(), features.numpy(), metric="cosine")
    neighbor_distances = np.take_along_axis(cosine, nearest[:, 1:], axis=1)
    normalized = neighbor_distances / np.linalg.norm(neighbor_distances, axis=1, keepdims=True)
    similarities = np.exp(-normalized)
    expected_weights = np.concatenate((similarities.max(1, keepdims=True), similarities), axis=1)[:, :8]
    np.testing.assert_array_equal(edges[1].reshape(20, 8).numpy(), nearest[:, :8])
    np.testing.assert_allclose(weights.reshape(20, 8).numpy(), expected_weights, atol=1e-6)


def test_graph_isolates_tissues_and_handles_ties_singletons_and_zeros():
    features = torch.zeros(5, 4)
    coords = torch.zeros(5, 2)
    tissues = torch.tensor([0, 0, 1, 1, 2])
    edges, weights = build_neighbor_graph(features, coords, tissues)
    assert torch.equal(tissues[edges[0]], tissues[edges[1]])
    assert torch.equal(weights, torch.ones_like(weights))
    assert edges[:, -1].tolist() == [4, 4]
    assert edges[:, :2].tolist() == [[0, 0], [0, 1]]
    assert torch.equal(edges, build_neighbor_graph(features, coords, tissues)[0])
    with pytest.raises(ValueError, match="finite"):
        build_neighbor_graph(features, coords.fill_(float("nan")))


def test_nystrom_matches_numpy_reference_without_residual():
    torch.manual_seed(3)
    module = NystromAttention(dim=8, heads=2, dim_head=4, num_landmarks=4, residual=False).double()
    features = torch.randn(7, 8, dtype=torch.float64)
    array = np.pad(features.numpy(), ((1, 0), (0, 0)))
    qkv = array @ module.to_qkv.weight.detach().numpy().T
    query, key, value = qkv.reshape(8, 3, 2, 4).transpose(1, 2, 0, 3)
    query = query / 2
    q_landmarks = query.reshape(2, 4, 2, 4).mean(2)
    k_landmarks = key.reshape(2, 4, 2, 4).mean(2)

    def softmax(array):
        exp = np.exp(array - array.max(-1, keepdims=True))
        return exp / exp.sum(-1, keepdims=True)

    a = softmax(query @ k_landmarks.transpose(0, 2, 1))
    b = softmax(q_landmarks @ k_landmarks.transpose(0, 2, 1))
    c = softmax(q_landmarks @ key.transpose(0, 2, 1))
    inverse = b.transpose(0, 2, 1) / (np.abs(b).sum(-1).max() * np.abs(b).sum(-2).max())
    identity = np.eye(4)
    for _ in range(6):
        product = b @ inverse
        inverse = 0.25 * inverse @ (13 * identity - product @ (15 * identity - product @ (7 * identity - product)))
    transformed = ((a @ inverse) @ (c @ value)).transpose(1, 0, 2).reshape(8, 8)
    expected = transformed @ module.to_out[0].weight.detach().numpy().T + module.to_out[0].bias.detach().numpy()
    np.testing.assert_allclose(module(features).detach().numpy(), expected[-7:], atol=1e-10)


def test_nystrom_residual_preserves_upstream_channels_last_layout():
    torch.manual_seed(8)
    model = NystromAttention(dim=8, heads=2, dim_head=4, num_landmarks=2, residual_kernel=3)
    features = torch.randn(4, 8)
    with torch.no_grad():
        model.to_out[0].weight.copy_(torch.eye(8))
        model.to_out[0].bias.zero_()
        model.residual_conv.weight.fill_(1)
    actual = model(features)
    value = model.to_qkv(features).reshape(4, 3, 2, 4)[:, 2].permute(1, 0, 2)
    # kernel height 3 spans both heads; each output channel sums two channels
    # within its group. This tests the TF Conv2D layout, not a token convolution.
    expected = torch.empty_like(value)
    for channel in range(4):
        group_start = channel // 2 * 2
        expected[:, :, channel] = value[:, :, group_start:group_start + 2].sum((0, 2))
    model.residual_conv = None
    torch.testing.assert_close(actual - model(features), expected.transpose(0, 1).reshape(4, 8))


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("count", [1, 3, 9])
def test_model_dense_local_reference_and_backward(classes, count):
    torch.manual_seed(1)
    model = CAMIL(input_dim=4, num_classes=classes, hidden_dim=8, attention_dim=4,
                  neighbor_attention_dim=4, heads=2, dim_head=4, num_landmarks=4,
                  residual_kernel=3)
    features = torch.randn(count, 4)
    edges, weights = build_neighbor_graph(features, torch.randn(count, 2))
    output = model(features, edges, weights)
    dense = model.input_projection(features)
    global_context = dense + model.global_attention(dense)
    adjacency = torch.zeros(count, count)
    adjacency[edges[0], edges[1]] = weights
    expected_raw = ((model.query(global_context) @ model.key(global_context).T) / 2 * adjacency).sum(1)
    torch.testing.assert_close(output["neighbor_scores"], expected_raw)
    alpha = expected_raw.softmax(0)
    local = alpha[:, None] * model.value(dense)
    gate = (-local).sigmoid().square()
    fused = 2 * local * gate + 2 * global_context * (1 - gate)
    attention = model.attention_w(model.attention_v(fused).tanh() * model.attention_u(fused).sigmoid()).softmax(0)
    expected_logits = model.classifier((attention * fused).sum(0, keepdim=True))
    if classes == 2:
        expected_logits = torch.cat((torch.zeros_like(expected_logits), expected_logits), dim=1)
    torch.testing.assert_close(output["logits"], expected_logits)
    assert output["logits"].shape == (1, classes)
    torch.testing.assert_close(output["attention_weights"].sum(), torch.tensor(1.0))
    torch.nn.functional.cross_entropy(output["logits"], torch.tensor([1])).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_pinv_identity_and_singular_are_finite():
    identity = torch.eye(4).repeat(2, 1, 1)
    torch.testing.assert_close(iterative_pinv(identity), identity)
    assert torch.isfinite(iterative_pinv(torch.ones(2, 4, 4) / 4)).all()


def test_accumulation_matches_full_batch_including_partial_window(tmp_path, synthetic_root):
    path = write_config(tmp_path, synthetic_root)
    config = load_config(str(path))
    dataset = create_bag_dataset(config, "train")
    # Five bags exercise a full four-bag update and a one-bag tail.
    original_indices = dataset.indices
    dataset.indices = [original_indices[i] for i in (0, 6, 12, 1, 7)]
    torch.manual_seed(8)
    from camil.model import create_model
    model_a, model_b = create_model(config), create_model(config)
    model_b.load_state_dict(model_a.state_dict())
    criterion = GeneralizedCrossEntropyLoss()
    weights = torch.tensor([0.5, 1.5, 2.0])
    loader_a = create_loader(dataset, config, batch_size=2)
    loader_b = create_loader(dataset, config, batch_size=4)
    run_epoch(model_a, loader_a, criterion, "cpu", torch.optim.SGD(model_a.parameters(), lr=0.01), 2, weights)
    run_epoch(model_b, loader_b, criterion, "cpu", torch.optim.SGD(model_b.parameters(), lr=0.01), 1, weights)
    for first, second in zip(model_a.parameters(), model_b.parameters()):
        torch.testing.assert_close(first, second)


@pytest.mark.parametrize("key,value", [("neighbors", 99), ("batch_size", 0),
                                         ("random_seed", -1), ("dropout", 1),
                                         ("q", 2), ("residual_kernel", 2),
                                         ("train_ratio", 0.1)])
def test_invalid_config(tmp_path, synthetic_root, key, value):
    path = write_config(tmp_path, synthetic_root, **{key: value})
    with pytest.raises(ValueError):
        load_config(str(path))


def test_train_evaluate_and_frozen_contract(tmp_path, synthetic_root):
    path = write_config(tmp_path, synthetic_root)
    artifacts = train(str(path))
    run_dir = Path(artifacts["run_dir"])
    for name in ("best_model.pth", "final_model.pth", "training_history.json",
                 "training_history.png", "config.yaml", "split_manifest.json"):
        assert (run_dir / name).is_file()
    history = json.loads(Path(artifacts["history"]).read_text())
    assert set(history) == {"train", "val", "val_slide"}
    assert len(history["train"]["loss"]) == 2
    expected = evaluate_checkpoint(str(path))
    assert set(expected) == {"tissue_val", "slide_val", "tissue_test", "slide_test"}
    for result in expected.values():
        assert np.asarray(result["confusion_matrix"]).shape == (3, 3)
        for artifact in result["artifacts"].values():
            assert Path(artifact).is_file()
    # Runtime architecture, class count, seed and data-root edits must not alter
    # evaluation; the checkpoint carries all of those settings.
    raw = yaml.safe_load(path.read_text())
    raw.update(hidden_dim=16, num_classes=2, random_seed=9, data_root="missing",
               evaluation_batch_size=3, slide_evaluation_batch_size=2)
    path.write_text(yaml.safe_dump(raw))
    actual = evaluate_checkpoint(str(path))
    for key in expected:
        assert actual[key]["confusion_matrix"] == expected[key]["confusion_matrix"]
        assert actual[key]["loss"] == expected[key]["loss"]
    # A changed dataset cannot silently regenerate a different held-out split.
    feature_path = next(synthetic_root.rglob("*_features.pt"))
    feature_path.unlink()
    with pytest.raises(ValueError, match="membership"):
        evaluate_checkpoint(str(path), splits=("train", "val", "test"))


def test_dated_runs_and_explicit_checkpoint_paths(tmp_path, synthetic_root):
    path = write_config(tmp_path, synthetic_root)
    first = load_config(str(path))
    first_dir = allocate_training_run(first)
    torch.save({}, first["paths"]["checkpoint"])
    second = load_config(str(path))
    second_dir = allocate_training_run(second)
    assert first_dir != second_dir
    assert resolve_checkpoint(load_config(str(path))) == Path(first["paths"]["checkpoint"])
    # An incomplete newer run must not hide the last usable checkpoint.
    explicit = tmp_path / "custom" / "chosen.pth"
    path = write_config(tmp_path, synthetic_root, paths={"checkpoint": str(explicit)})
    config = load_config(str(path))
    assert allocate_training_run(config) == explicit.parent
    assert config["paths"]["checkpoint"] == str(explicit)
