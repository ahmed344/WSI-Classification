"""Verify that tile maps preserve the margins of the original tissue."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from PIL import Image

from camil import visualize_attention as camil
from clam import visualize_attention as clam
from feature_extraction.geometry import TileGeometry
from logistic_regression.visualize_attribution import save_attribution_figure


@pytest.mark.parametrize("legacy", [False, True])
def test_native_frame_across_all_panels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool,
) -> None:
    """Uniform legacy offsets must move polygons within a fixed level-zero frame."""
    image = tmp_path / "source.png"
    Image.new("RGB", (1371, 853)).save(image)
    geometry = TileGeometry(448 if legacy else 224, legacy_offset=legacy)
    centers = geometry.centers(np.array([[224, 224], [672, 224]]) if legacy
                               else np.array([[112, 112], [336, 112]]))
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda figure, *a, **kw: figures.append(figure))
    common = dict(
        image_path=image, thumbnail_size=64, coordinates=centers, tile_size=geometry.tile_size,
        output_path=tmp_path / "map.png", predicted_class="A", true_class="A",
    )
    labels = dict(
        class_names=["A", "B"], predicted_index=0, slide_name="slide", tissue_name="tissue",
        predicted_probability=0.8, class_probabilities=np.array([0.8, 0.2]),
    )
    attention = np.array([[0.7, 0.3]])
    evidence = np.array([[0.1, 0.2], [-0.1, -0.2]])
    clam.save_attention_evidence_figure(
        **common, **labels, branch_attention=attention, branch_names=["Shared"],
        class_evidence=evidence, bag_evidence_sums=evidence.sum(axis=1),
    )
    camil.save_attention_evidence_figure(
        **common, maps=attention, names=["MIL attention"], classes=["A", "B"],
        probabilities=[0.8, 0.2], evidence=evidence, attribution=np.abs(evidence).sum(axis=0),
        title="Sample", target="logit", target_scores=evidence.sum(axis=1),
        biases=np.zeros(2), color_limit=0.25, dpi=50,
    )
    save_attribution_figure(**common, **labels, mean_evidence=evidence, std_evidence=evidence)
    assert len(figures) == 3
    for figure, panel_count in zip(figures, (4, 4, 9)):
        panels = [axis for axis in figure.axes if axis.images or any(
            isinstance(artist, PolyCollection) for artist in axis.collections
        )]
        assert len(panels) == panel_count + 1
        for axis in panels:
            assert axis.get_xlim() == (0, 1371)
            assert axis.get_ylim() == (853, 0)
            if not axis.images:
                vertices = axis.collections[0].get_paths()[0].vertices
                origin = [224, 224] if legacy else [0, 0]
                np.testing.assert_array_equal(vertices.min(axis=0), origin)
                np.testing.assert_array_equal(np.ptp(vertices, axis=0), [geometry.tile_size] * 2)
