"""QuantShape Lab: extensible 3D solid geometry tools."""

from .engine import GridSpec, estimate_intersections
from .geometry import SHAPE_FACTORIES, make_solid

__all__ = ["GridSpec", "SHAPE_FACTORIES", "estimate_intersections", "make_solid"]
