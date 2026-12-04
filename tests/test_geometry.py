import numpy as np
import pytest

from quantshape.geometry import (
    Cone, PlatonicSolid, Trihyperboloid, SHAPE_FACTORIES, make_solid
)


def test_cone_contains_axis_and_excludes_outside():
    cone = Cone(radius=1, height=2)
    points = np.array([[0, 0, 1], [2, 0, 1], [0, 0, 3], [0.4, 0, 1]])
    assert cone.contains(points).tolist() == [True, False, False, True]


def test_trihyperboloid_contains_origin_and_rejects_far_point():
    shape = Trihyperboloid()
    points = np.array([[0, 0, 0], [3, 0, 0]])
    assert shape.contains(points).tolist() == [True, False]


@pytest.mark.parametrize("name", [
    "Tetrahedron", "Cube", "Octahedron", "Dodecahedron", "Icosahedron"
])
def test_platonic_solid_contains_origin(name):
    solid = PlatonicSolid(name)
    assert solid.contains(np.array([[0.0, 0.0, 0.0]]))[0]


def test_all_seven_factories_are_registered():
    assert len(SHAPE_FACTORIES) == 7
    for name in SHAPE_FACTORIES:
        assert make_solid(name).name == name


def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        make_solid("Not a solid")
