# QuantShape Lab

An interactive Python application for exploring 3D solids and estimating their shared
**intersection volumes**. It includes a shape registry designed for future extensions,
a Streamlit control panel, Plotly 3D rendering, and automated tests.

The visual style takes inspiration from the orange, curved, gridded mathematical surface
in the supplied Wolfram MathWorld screenshot.

## Features

- Add cones, tri-hyperboloids, and all five Platonic solids:
  - tetrahedron
  - cube (hexahedron)
  - octahedron
  - dodecahedron
  - icosahedron
- Set each solid's center coordinates independently.
- Randomize positions manually or enable automatic random motion.
- View all solids in a rotatable 3D scene.
- Estimate pairwise and higher-order intersection volumes.
- Adjust numerical grid resolution to trade speed for precision.
- Extend the application by implementing the `Solid` protocol and registering a shape.

## What does "overlapping area" mean in 3D?

For three-dimensional solids, the natural measure of shared space is **volume**.
The app reports the estimated volume common to each combination of two or more solids.
It does not calculate the surface area of the intersection boundary.

## Numerical method and limitations

The app samples a regular 3D grid and tests whether each grid point lies inside each
solid. The number of grid cells inside an intersection, multiplied by the cell volume,
gives an approximation of the intersection volume.

This method is intentionally general: new shapes only need an `contains()` method.
It is not an exact symbolic geometry solver. Results depend on grid resolution and
the chosen world bounds. Increase resolution to improve the estimate, at the cost of
runtime and memory. Very thin features can be missed by a coarse grid.

The built-in tri-hyperboloid is the bounded intersection of these three inequalities:

- `x² + y² - z² <= 1`
- `y² + z² - x² <= 1`
- `z² + x² - y² <= 1`

The cone is aligned to the local z-axis, with its base at `z = 0` and tip at `z = height`.
Platonic solids are centered at their own origin and scaled by their circumradius.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/quantshape-lab.git
cd quantshape-lab

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

streamlit run app.py
```

## Run tests

```bash
pytest
```

## Project layout

```text
quantshape-lab/
├── app.py
├── pyproject.toml
├── README.md
├── src/
│   └── quantshape/
│       ├── __init__.py
│       ├── geometry.py
│       └── engine.py
└── tests/
    ├── test_geometry.py
    └── test_engine.py
```

## Adding a new shape

1. Create a class in `geometry.py` implementing the `Solid` protocol:
   - a `name` property
   - a `contains(points)` method accepting an `(N, 3)` NumPy array
   - a `local_bounds` property returning `((xmin, ymin, zmin), (xmax, ymax, zmax))`
2. Add a factory entry to `SHAPE_FACTORIES`.
3. Add any shape-specific parameters to the Streamlit controls in `app.py`.

The intersection engine is independent of the concrete shape classes.

## Disclaimer

This is an educational numerical geometry application. Its volume estimates are
approximations, not certified geometric measurements.
