import numpy as np
import pytest

from quantshape.engine import GridSpec, PlacedSolid, estimate_intersections
from quantshape.geometry import PlatonicSolid

Cube = lambda: PlatonicSolid("Cube")


def test_identical_cubes_have_positive_intersection():
    a = PlacedSolid("a", Cube(), (0, 0, 0))
    b = PlacedSolid("b", Cube(), (0, 0, 0))
    result = estimate_intersections([a, b], GridSpec(-2, 2, 32))
    assert len(result.combination_volumes) == 1
    assert result.combination_volumes[0]["volume"] > 0


def test_disjoint_cubes_have_no_intersection():
    a = PlacedSolid("a", Cube(), (-2, 0, 0))
    b = PlacedSolid("b", Cube(), (2, 0, 0))
    result = estimate_intersections([a, b], GridSpec(-4, 4, 32))
    assert result.combination_volumes == []


def test_three_way_intersection_is_reported():
    shapes = [
        PlacedSolid(key, Cube(), (0, 0, 0))
        for key in ("a", "b", "c")
    ]
    result = estimate_intersections(shapes, GridSpec(-2, 2, 24))
    assert any(len(row["shapes"]) == 3 for row in result.combination_volumes)


def test_shape_limit_is_enforced():
    shapes = [PlacedSolid(str(i), Cube(), (0, 0, 0)) for i in range(9)]
    with pytest.raises(ValueError):
        estimate_intersections(shapes)


def test_invalid_grid_rejected():
    with pytest.raises(ValueError):
        GridSpec(2, 1, 20)
