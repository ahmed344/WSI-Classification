"""Verify multiscale reads never leave the original selected regions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from feature_extraction.utils import derive_tiles, read_selection


def _selection(cells: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(i, 448 * x + 224, 448 * y + 224) for i, (x, y) in enumerate(cells)],
        columns=["id", "x", "y"],
    )


def _block(x: int, y: int, side: int) -> list[tuple[int, int]]:
    return [(x + dx, y + dy) for dy in range(side) for dx in range(side)]


def test_read_indexed_selection_and_preserve_full_parent_order(tmp_path: Path) -> None:
    source = tmp_path / "source_tiles.csv"
    source.write_text(",id,x,y\n8,40,672,672\n7,60,1120,224\n5,10,224,224\n")
    original = source.read_bytes()
    dimensions = (1200, 896)
    selected = read_selection(source, dimensions)
    assert selected.values.tolist() == [[40, 672, 672], [60, 1120, 224], [10, 224, 224]]
    tiles = derive_tiles(selected, dimensions, 448, slide=object())
    assert tiles.values.tolist() == [[0, 672, 672], [1, 224, 224]]
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "csv",
    [
        "x,y\n224,224",
        "id,x,y\n0,224,224\n0,224,672",
        "id,x,y\n0,224,224\n1,224,224",
        "id,x,y\n0,224,448",
        "id,x,y\n0,672,224",
        "id,x,y\n0,224,-224",
        "id,x,y\n0,224.1,224",
        "id,x,y\n0,,224",
        "id,x,y\n0,nonnumeric,224",
    ],
)
def test_reject_invalid_selection(tmp_path: Path, csv: str) -> None:
    source = tmp_path / "source_tiles.csv"
    source.write_text(csv)
    with pytest.raises(ValueError):
        read_selection(source, (672, 896))


def test_subdivide_selected_regions_only_and_keep_complete_edge_children() -> None:
    dimensions = (3 * 448 + 225, 448 + 225)
    parents = _selection([(3, 1), (0, 1), (3, 0), (0, 0)])
    upper = derive_tiles(parents, dimensions, 224)
    assert list(zip(upper.x, upper.y)) == [
        (x, y) for y in (112, 336, 560) for x in (112, 336, 1456)
    ]

    image = np.full((dimensions[1], dimensions[0], 3), (150, 100, 120), dtype=np.uint8)
    image[:448, :448] = 255
    image[:56, :448] = (150, 100, 120)  # top left child just meets the threshold
    image[0, 224] = 255  # top right misses by one pixel
    image[224:448, 224:448] = (150, 100, 120)
    reads = []

    class Slide:
        def read_region(self, origin, level, size):
            x, y = origin
            w, h = size
            assert level == 0
            reads.append((origin, size))
            return Image.fromarray(image[y:y + h, x:x + w])

    tiles = derive_tiles(parents, dimensions, 224, slide=Slide())
    assert tiles.id.tolist() == list(range(7))
    assert list(zip(tiles.x, tiles.y)) == [
        (112, 112), (1456, 112), (336, 336), (1456, 336),
        (112, 560), (336, 560), (1456, 560),
    ]
    assert sorted(reads) == [
        ((0, 0), (448, 448)), ((0, 448), (448, 224)),
        ((1344, 0), (224, 448)), ((1344, 448), (224, 224)),
    ]


@pytest.mark.parametrize("factor", [2, 4])
def test_merge_best_nonzero_phase_ignores_partial_parents(factor: int) -> None:
    side = factor * 448
    left, top = 1, factor - 1
    # A complete 2x2 grid of larger tiles, plus a partial rightmost column.
    cells = _block(left, top, 2 * factor)
    cells.extend((left + 2 * factor, top + i) for i in range(2 * factor))
    dimensions = ((left + 2 * factor) * 448 + 225, (top + 2 * factor) * 448)
    tiles = derive_tiles(_selection(cells[::-1]), dimensions, side, slide=object())
    assert tiles.id.tolist() == list(range(4))
    assert list(zip(tiles.x, tiles.y)) == [
        (left * 448 + side // 2 + dx, top * 448 + side // 2 + dy)
        for dy in (0, side) for dx in (0, side)
    ]


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("other_y", [1, 0])
def test_global_phase_breaks_ties_top_then_left(factor: int, other_y: int) -> None:
    side = 448 * factor
    left = (factor - 1, 0)
    right = (3 * factor, other_y)
    cells = _block(*left, factor) + _block(*right, factor)
    tiles = derive_tiles(_selection(cells), (4 * side, 2 * side), side)
    chosen = left if other_y else right
    assert tiles.values.tolist() == [[0, chosen[0] * 448 + side // 2, side // 2]]


@pytest.mark.parametrize("factor", [2, 4])
def test_merge_never_bridges_unselected_gap(factor: int) -> None:
    side = 448 * factor
    cells = _block(0, 0, factor)
    cells.remove((1, 1))
    cells.append((factor + 1, factor + 1))
    tiles = derive_tiles(_selection(cells), (2 * side, 2 * side), side)
    assert tiles.empty
    assert list(tiles.columns) == ["id", "x", "y"]
    assert all(pd.api.types.is_integer_dtype(dtype) for dtype in tiles.dtypes)


@pytest.mark.parametrize("side", [224, 448, 896, 1792])
def test_empty_selection_returns_an_empty_grid(side: int) -> None:
    tiles = derive_tiles(_selection([]), (2000, 2000), side)
    assert tiles.empty
    assert all(pd.api.types.is_integer_dtype(dtype) for dtype in tiles.dtypes)
