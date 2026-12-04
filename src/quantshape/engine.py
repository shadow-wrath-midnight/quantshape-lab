"""Voxel-grid intersection-volume estimator."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import prod
from typing import Iterable

import numpy as np

from .geometry import Solid


@dataclass(frozen=True)
class GridSpec:
    minimum: float = -3.5
    maximum: float = 3.5
    resolution: int = 42

    def __post_init__(self):
        if self.minimum >= self.maximum:
            raise ValueError("minimum must be less than maximum")
        if self.resolution < 12:
            raise ValueError("resolution must be at least 12")

    @property
    def axis(self) -> np.ndarray:
        return np.linspace(self.minimum, self.maximum, self.resolution, endpoint=False) + self.step / 2

    @property
    def step(self) -> float:
        return (self.maximum - self.minimum) / self.resolution

    @property
    def cell_volume(self) -> float:
        return self.step ** 3


@dataclass(frozen=True)
class PlacedSolid:
    shape_id: str
    solid: Solid
    center: tuple[float, float, float]


@dataclass
class IntersectionResult:
    masks: dict[str, np.ndarray]
    combination_volumes: list[dict]
    cell_volume: float

    @property
    def shared_mask(self) -> np.ndarray:
        if not self.masks:
            return np.zeros((0, 0, 0), dtype=bool)
        stack = np.stack(list(self.masks.values()), axis=0)
        return stack.sum(axis=0) >= 2


def _grid_points(spec: GridSpec) -> np.ndarray:
    axis = spec.axis
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def estimate_intersections(
    shapes: Iterable[PlacedSolid],
    spec: GridSpec = GridSpec(),
    max_shapes: int = 8,
) -> IntersectionResult:
    """Estimate all pairwise and higher-order shared volumes.

    Each combination is evaluated from boolean occupancy masks. At most ``max_shapes``
    are accepted because the number of combinations grows exponentially.
    """
    placed = list(shapes)
    if len(placed) > max_shapes:
        raise ValueError(f"At most {max_shapes} shapes are supported in one calculation")
    points = _grid_points(spec)
    masks: dict[str, np.ndarray] = {}

    for item in placed:
        local = points - np.asarray(item.center, dtype=float)
        masks[item.shape_id] = item.solid.contains(local).reshape(
            (spec.resolution,) * 3
        )

    results: list[dict] = []
    ids = list(masks)
    for size in range(2, len(ids) + 1):
        for group in combinations(ids, size):
            common = np.logical_and.reduce([masks[key] for key in group])
            cells = int(np.count_nonzero(common))
            if cells:
                results.append({
                    "shapes": group,
                    "count": cells,
                    "volume": cells * spec.cell_volume,
                })

    results.sort(key=lambda row: (len(row["shapes"]), -row["volume"], row["shapes"]))
    return IntersectionResult(masks, results, spec.cell_volume)
