from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from skimage.measure import marching_cubes
from streamlit_autorefresh import st_autorefresh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from quantshape.engine import GridSpec, PlacedSolid, estimate_intersections
from quantshape.geometry import SHAPE_FACTORIES, make_solid

st.set_page_config(page_title="QuantShape Lab", page_icon="◈", layout="wide")

st.markdown("""
<style>
    .stApp { background: #fbfaf7; }
    [data-testid="stSidebar"] { background: #f1eee7; }
    h1, h2, h3 { letter-spacing: -0.035em; }
    div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #e8dfd0;
        padding: 12px 16px; border-radius: 12px;
    }
    .hero-note { color: #766d60; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

st.title("◈ QuantShape Lab")
st.markdown(
    '<p class="hero-note">A numerical playground for 3D solids and their shared volume.</p>',
    unsafe_allow_html=True,
)

if "shapes" not in st.session_state:
    st.session_state.shapes = []
if "next_id" not in st.session_state:
    st.session_state.next_id = 1
if "auto_move" not in st.session_state:
    st.session_state.auto_move = False

def add_shape(name: str):
    sid = f"shape-{st.session_state.next_id}"
    st.session_state.next_id += 1
    st.session_state.shapes.append({
        "id": sid, "type": name, "x": 0.0, "y": 0.0, "z": 0.0
    })

with st.sidebar:
    st.header("Shape controls")
    new_type = st.selectbox("Add a solid", list(SHAPE_FACTORIES), key="new_shape_type")
    if st.button("＋ Add shape", use_container_width=True):
        add_shape(new_type)
        st.rerun()

    st.divider()
    st.subheader("Position & motion")
    if st.button("Randomize all positions", use_container_width=True, disabled=not st.session_state.shapes):
        for shape in st.session_state.shapes:
            shape.update({
                "x": random.uniform(-1.5, 1.5),
                "y": random.uniform(-1.5, 1.5),
                "z": random.uniform(-1.5, 1.5),
            })
        st.rerun()

    st.session_state.auto_move = st.toggle(
        "Move shapes randomly", value=st.session_state.auto_move,
        help="Automatically changes each shape's center at a short interval."
    )
    if st.session_state.auto_move and st.session_state.shapes:
        st_autorefresh(interval=900, key="random-motion-refresh")
        for shape in st.session_state.shapes:
            for axis in ("x", "y", "z"):
                shape[axis] = float(np.clip(
                    shape[axis] + random.uniform(-0.18, 0.18), -2.0, 2.0
                ))

    st.divider()
    st.subheader("Calculation")
    resolution = st.slider(
        "Grid resolution", min_value=20, max_value=72, value=42, step=2,
        help="Higher resolution improves the estimate but takes longer."
    )
    world_extent = st.slider("World bounds (±)", 2.5, 5.0, 3.5, 0.5)
    st.caption("Maximum of 8 solids per calculation.")

    if st.button("Clear all shapes", use_container_width=True):
        st.session_state.shapes = []
        st.session_state.auto_move = False
        st.rerun()

    st.divider()
    st.caption("Inspired by the orange, curved mathematical surface in your reference image.")

# Individual coordinate controls
if st.session_state.shapes:
    st.subheader("Scene objects")
    for shape in st.session_state.shapes:
        with st.expander(f"{shape['type']} · {shape['id']}", expanded=True):
            cols = st.columns(3)
            for axis, col in zip(("x", "y", "z"), cols):
                shape[axis] = col.number_input(
                    axis.upper(), value=float(shape[axis]), min_value=-5.0,
                    max_value=5.0, step=0.1, key=f"{shape['id']}-{axis}"
                )
            if st.button("Remove", key=f"remove-{shape['id']}"):
                st.session_state.shapes = [
                    item for item in st.session_state.shapes if item["id"] != shape["id"]
                ]
                st.rerun()
else:
    st.info("Add a solid from the left sidebar to begin building a 3D scene.")

placed = [
    PlacedSolid(
        item["id"], make_solid(item["type"]),
        (float(item["x"]), float(item["y"]), float(item["z"]))
    )
    for item in st.session_state.shapes
]

if placed:
    spec = GridSpec(-world_extent, world_extent, resolution)
    with st.spinner("Sampling the 3D scene and estimating intersections…"):
        result = estimate_intersections(placed, spec)

    left, right = st.columns([1.65, 1])
    with right:
        st.subheader("Shared volume")
        st.metric("Solids in scene", len(placed))
        st.metric("Intersecting combinations", len(result.combination_volumes))
        if result.combination_volumes:
            rows = [{
                "Intersection": " ∩ ".join(row["shapes"]),
                "Solids": len(row["shapes"]),
                "Estimated volume": row["volume"],
            } for row in result.combination_volumes]
            df = pd.DataFrame(rows)
            st.dataframe(
                df.style.format({"Estimated volume": "{:.4f}"}),
                use_container_width=True, hide_index=True, height=360
            )
            st.caption("Includes pairwise, triple, and higher-order intersections.")
        else:
            st.info("No shared volume was detected at the current grid resolution.")
        st.caption(
            f"Voxel estimate · cell volume {spec.cell_volume:.5f} · "
            f"{resolution}³ sample points"
        )


    with left:
        st.subheader("3D geometry")
        fig = go.Figure()
        palette = ["#f59e0b", "#e76f51", "#e9c46a", "#2a9d8f",
                "#457b9d", "#9b5de5", "#f15bb5", "#8d6e63"]

        axis = spec.axis

        for idx, item in enumerate(placed):
            mask = result.masks[item.shape_id]

            if not mask.any():
                continue

            try:
                verts, faces, _, _ = marching_cubes(
                    mask.astype(np.float32), level=0.5, step_size=1
                )

                # Convert grid indices into world coordinates.
                verts = spec.minimum + (verts + 0.5) * spec.step

                fig.add_trace(go.Mesh3d(
                    x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                    name=item.solid.name,
                    color=palette[idx % len(palette)],
                    opacity=0.68,
                    flatshading=False,
                    hovertemplate=f"{item.solid.name}<extra></extra>"
                ))

            except ValueError as exc:
                st.warning(f"Could not render {item.solid.name}: {exc}")

        # Render the shared region once, outside the loop.
        shared = result.shared_mask

        if shared.any():
            try:
                verts, faces, _, _ = marching_cubes(
                    shared.astype(np.float32), level=0.5
                )

                verts = spec.minimum + (verts + 0.5) * spec.step

                fig.add_trace(go.Mesh3d(
                    x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                    name="Shared region",
                    color="#7c3aed",
                    opacity=0.9,
                    hovertemplate="Region occupied by 2+ solids<extra></extra>"
                ))

            except ValueError as exc:
                st.warning(f"Could not render shared region: {exc}")

        fig.update_layout(
            height=650, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="#fbfaf7", plot_bgcolor="#fbfaf7",
            scene=dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                aspectmode="cube",
                xaxis=dict(range=[-world_extent, world_extent], backgroundcolor="#fbfaf7"),
                yaxis=dict(range=[-world_extent, world_extent], backgroundcolor="#fbfaf7"),
                zaxis=dict(range=[-world_extent, world_extent], backgroundcolor="#fbfaf7"),
            ),
            legend=dict(orientation="h", y=-0.05)
        )

        st.plotly_chart(fig, use_container_width=True)

    with st.expander("How to interpret the result"):
        st.write(
            "Each row represents the volume common to exactly the listed set of solids. "
            "For example, A ∩ B ∩ C counts only the grid cells contained by all three. "
            "The purple overlay shows cells occupied by at least two solids."
        )
else:
    st.markdown("### Start with a solid")
    st.write(
        "Choose a cone, tri-hyperboloid, or one of the five Platonic solids in the "
        "sidebar. Add several objects, set their centers, and inspect the shared volume."
    )

st.divider()
st.caption("QuantShape Lab · numerical estimates, not exact symbolic geometry.")
