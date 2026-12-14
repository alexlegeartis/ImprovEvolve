import json
import numpy as np
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def hexagon_vertices(center, angle, side):
    """
    Return 6x2 array of hexagon vertices.
    """
    cx, cy = center
    angles = angle + np.linspace(0, 2 * np.pi, 6, endpoint=False)
    return np.stack([
        cx + side * np.cos(angles),
        cy + side * np.sin(angles)
    ], axis=1)


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from shapely.geometry import Polygon as SPolygon
from shapely.geometry import MultiPolygon

def shapely_to_patches(geom, ax=None, facecolor=None, edgecolor=None, linewidth=0, alpha=1.0):
    """
    Convert a Shapely Polygon or MultiPolygon into a list of matplotlib Patch objects.
    Holes are rendered by drawing the hole polygons filled with the axis background color
    (so they appear as real holes even without using an 'evenodd' fill rule).
    """
    if ax is None:
        ax = plt.gca()
    bg_color = ax.get_facecolor()

    patches = []

    def add_polygon(poly, fc, ec, lw, a):
        coords = np.asarray(poly.exterior.coords)
        if coords.shape[0] < 4:  # not a valid polygon
            return
        patches.append(mpatches.Polygon(coords, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=a))
        # draw holes on top using background color to "punch out"
        for interior in poly.interiors:
            icoords = np.asarray(interior.coords)
            if icoords.shape[0] < 4:
                continue
            patches.append(mpatches.Polygon(icoords, closed=True, facecolor=bg_color, edgecolor=None, linewidth=0, alpha=1.0))

    if geom.is_empty:
        return patches

    if isinstance(geom, SPolygon):
        add_polygon(geom, facecolor, edgecolor, linewidth, alpha)
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            add_polygon(poly, facecolor, edgecolor, linewidth, alpha)
    else:
        # unsupported geometry types are ignored
        pass

    return patches


def _plot_configuration(
    centers,
    angles,
    inner_side=1.0,
    outer_side=None,
    save_path="best_hexagons_from_file.png",
    show=True,
    dpi=150,
    *,
    face_color="#E99696", # red, "#C0C0C0" is light gray from the article
    edge_color="#0D0D0D", # "#1a1a1a" is lighter
    outer_edge_buffer=0.05,   # outward buffer for outer edge (data units)
    inner_edge_buffer=0.02,   # inward buffer for inner edges (data units)
    join_style=2,             # 1=round, 2=mitre (sharp)
):
    """
    Plot where:
      - outer hexagon (if present) has an outside-only edge band
      - inner hexagons have an inside-only edge band

    Uses shapely_to_patches to correctly render polygons with holes.
    """
    centers = np.asarray(centers)
    angles = np.asarray(angles)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Outer hexagon: outside-only band (expanded - original)
    if outer_side is not None:
        outer_center = np.array([0.0, 0.0])
        outer_angle = 0.0
        outer_verts = np.asarray(hexagon_vertices(outer_center, outer_angle, outer_side))
        outer_shp = SPolygon(outer_verts)

        expanded = outer_shp.buffer(outer_edge_buffer, join_style=join_style)
        if not expanded.is_empty:
            band = expanded.difference(outer_shp)
            for patch in shapely_to_patches(band, ax=ax, facecolor="#111111", edgecolor=None):
                ax.add_patch(patch)

        # draw the outer outline (optional)
        # ax.add_patch(mpatches.Polygon(outer_verts, closed=True, facecolor='none', edgecolor="#888888", linewidth=3))

    # Inner hexagons: inside-only band (original - shrunken)
    for i, (c, a) in enumerate(zip(centers, angles)):
        verts = np.asarray(hexagon_vertices(c, a, inner_side))
        shp = SPolygon(verts)

        # draw base fill
        ax.add_patch(mpatches.Polygon(verts, closed=True, facecolor=face_color, edgecolor='none'))

        # compute inward buffer (negative)
        inner_buf = shp.buffer(-inner_edge_buffer, join_style=join_style) if inner_edge_buffer > 0 else shp

        # If buffer collapsed, skip the ring
        if inner_buf.is_empty:
            continue

        inner_band = shp.difference(inner_buf)
        # draw inner band (this correctly handles holes now)
        for patch in shapely_to_patches(inner_band, ax=ax, facecolor=edge_color, edgecolor=None):
            ax.add_patch(patch)

        # draw the central shrunken polygon on top to preserve center fill
        for patch in shapely_to_patches(inner_buf, ax=ax, facecolor=face_color, edgecolor=None):
            ax.add_patch(patch)

    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax

def plot_target_configuration(
    log_file=None,
    centers=None,
    angles=None,
    target_fitness=0.0,
    inner_side=1.0,
    outer_side=None,
    save_path="best_hexagons_from_file.png",
    show=True,
    dpi=150,
):
    """
    Plots a hexagon configuration. Can read from a JSONL log file or accept
    centers and angles directly.

    Args:
        log_file: path to the incremental log file (optional if centers/angles provided)
        centers: array of shape (N, 2) with hexagon centers (optional if log_file provided)
        angles: array of shape (N,) with hexagon angles (optional if log_file provided)
        target_fitness: fitness value to match as closely as possible (only used with log_file)
        inner_side: side length of the inner hexagons
        outer_side: side length of the outer hexagon (optional, auto-computed from fitness if reading from file)
        save_path: output PNG path
        show: whether to display the plot
        dpi: figure resolution
    """
    if centers is not None and angles is not None:
        # Direct input mode
        centers = np.array(centers)
        angles = np.array(angles)
        _plot_configuration(centers, angles, inner_side, outer_side, save_path, show, dpi)
    elif log_file is not None:
        # File input mode
        best_config = None
        best_distance = np.inf

        # --- Scan file and keep configuration closest to target_fitness ---
        with open(log_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                config = json.loads(line)
                fitness = config["fitness"]

                distance = abs(fitness - target_fitness)
                if distance < best_distance:
                    best_distance = distance
                    best_config = config

        if best_config is None:
            raise ValueError("Log file is empty or contains no valid entries")

        centers = np.array(best_config["centers"])
        angles = np.array(best_config["angles"])
        outer_side = -best_config["fitness"]  # fitness is negative outer hex side
        
        _plot_configuration(centers, angles, inner_side, outer_side, save_path, show, dpi)
    else:
        raise ValueError("Either log_file or both centers and angles must be provided")



from helper import compute_outer_hex_side_length

def load_centers_and_angles(num_hex=12):
    path = BASE_DIR / f"best_config_{num_hex}.json"
    with open(path, "r") as f:
        data = json.load(f)
    return data["centers"], data["angles"]

for num_hex in range(8, 33, 1):
    try:
        centers, angles = load_centers_and_angles(num_hex)
    except:
        continue
    # metrics = validate_hexagons((centers, angles))
    out_side = compute_outer_hex_side_length(centers, angles)
    print(out_side)

    plot_target_configuration(
        centers=centers, angles=angles,
        inner_side=1.0,
        target_fitness=0,
        outer_side=out_side,
        save_path=BASE_DIR / f"figs/hex{num_hex}_side_{round(out_side, 5)}.svg"
)