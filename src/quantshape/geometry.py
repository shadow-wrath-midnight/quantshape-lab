"""Solid definitions and factories.

All solids are defined in local coordinates. The engine applies translation by each
shape's center before calling ``contains``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import sqrt
from typing import Callable, Protocol

import numpy as np
from scipy.spatial import ConvexHull


class Solid(Protocol):
    """Interface required by the numerical intersection engine."""

    @property
    def name(self) -> str: ...

    @property
    def local_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return a boolean array indicating which local points are inside."""


@dataclass(frozen=True)
class Cone:
    radius: float = 1.0
    height: float = 2.0

    @property
    def name(self) -> str:
        return "Cone"

    @property
    def local_bounds(self):
        return ((-self.radius, -self.radius, 0.0), (self.radius, self.radius, self.height))

    def contains(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points)
        z = p[:, 2]
        allowed_radius = self.radius * (1.0 - z / self.height)
        radial_sq = p[:, 0] ** 2 + p[:, 1] ** 2
        return (z >= 0) & (z <= self.height) & (radial_sq <= allowed_radius ** 2)


@dataclass(frozen=True)
class Trihyperboloid:
    """Bounded solid defined by the intersection of three hyperboloid inequalities."""

    @property
    def name(self) -> str:
        return "Trihyperboloid"

    @property
    def local_bounds(self):
        # Summing the three inequalities implies x²+y²+z² <= 3.
        r = sqrt(3.0)
        return ((-r, -r, -r), (r, r, r))

    def contains(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points)
        x2, y2, z2 = p[:, 0] ** 2, p[:, 1] ** 2, p[:, 2] ** 2
        return (
            (x2 + y2 - z2 <= 1.0)
            & (y2 + z2 - x2 <= 1.0)
            & (z2 + x2 - y2 <= 1.0)
        )


def _platonic_vertices(kind: str) -> np.ndarray:
    """Return standard vertex coordinates; each set is normalized to radius 1."""
    phi = (1.0 + sqrt(5.0)) / 2.0

    if kind == "Tetrahedron":
        vertices = np.array([
            [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
        ], dtype=float)
    elif kind == "Cube":
        vertices = np.array(list(product((-1.0, 1.0), repeat=3)))
    elif kind == "Octahedron":
        vertices = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0],
            [0, -1, 0], [0, 0, 1], [0, 0, -1]
        ], dtype=float)
    elif kind == "Icosahedron":
        vertices = np.array([
            (0, a, b) for a in (-1, 1) for b in (-phi, phi)
        ] + [
            (a, b, 0) for a in (-1, 1) for b in (-phi, phi)
        ] + [
            (b, 0, a) for a in (-1, 1) for b in (-phi, phi)
        ], dtype=float)
    elif kind == "Dodecahedron":
        # The dodecahedron is the dual of the icosahedron: its vertices are
        # the normalized face-centers of the icosahedron.
        ico = _platonic_vertices("Icosahedron")
        hull = ConvexHull(ico)
        centers = []
        for face in hull.simplices:
            center = ico[face].mean(axis=0)
            center /= np.linalg.norm(center)
            centers.append(center)
        vertices = np.unique(np.round(np.asarray(centers), decimals=10), axis=0)
    else:
        raise ValueError(f"Unknown Platonic solid: {kind}")

    radii = np.linalg.norm(vertices, axis=1)
    vertices = vertices / radii.max()
    return vertices


@dataclass(frozen=True)
class PlatonicSolid:
    kind: str
    radius: float = 1.0

    @property
    def name(self) -> str:
        return self.kind

    @property
    def vertices(self) -> np.ndarray:
        return _platonic_vertices(self.kind) * self.radius

    @property
    def hull(self) -> ConvexHull:
        return ConvexHull(self.vertices)

    @property
    def local_bounds(self):
        r = self.radius
        return ((-r, -r, -r), (r, r, r))

    def contains(self, points: np.ndarray) -> np.ndarray:
        # ConvexHull equations are oriented so that inside points satisfy <= 0.
        equations = self.hull.equations
        signed = np.asarray(points) @ equations[:, :3].T + equations[:, 3]
        return np.all(signed <= 1e-10, axis=1)


SHAPE_FACTORIES: dict[str, Callable[[], Solid]] = {
    "Cone": Cone,
    "Trihyperboloid": Trihyperboloid,
    "Tetrahedron": lambda: PlatonicSolid("Tetrahedron"),
    "Cube": lambda: PlatonicSolid("Cube"),
    "Octahedron": lambda: PlatonicSolid("Octahedron"),
    "Dodecahedron": lambda: PlatonicSolid("Dodecahedron"),
    "Icosahedron": lambda: PlatonicSolid("Icosahedron"),
}


def make_solid(shape_name: str) -> Solid:
    """Create a default instance of a registered solid."""
    try:
        return SHAPE_FACTORIES[shape_name]()
    except KeyError as exc:
        raise ValueError(f"Shape '{shape_name}' is not registered") from exc
