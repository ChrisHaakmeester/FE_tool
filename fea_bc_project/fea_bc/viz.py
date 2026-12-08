"""3D view of the mesh and its boundary conditions (PyVista).

    plot_selection(mesh, selection)   -> preview what a rule selects, before adding it
    plot_setup(bcs)                   -> the whole setup: supports (blue), forces (arrows)

The geometry-building functions (setup_geometry) contain no rendering, so a GUI can reuse
them with its own plotter and add picking on top later.
"""
import numpy as np
from .mesh import Mesh
from .selection import Selection
from .model import BoundaryConditions

COLORS = {"constraint": "royalblue", "point_force": "crimson", "face_force": "orangered",
          "traction": "darkorange", "pressure": "seagreen"}


def _pv():
    try:
        import pyvista as pv
        return pv
    except ImportError as e:
        raise ImportError("The 3D view needs PyVista:  pip install pyvista") from e


def surface_polydata(mesh: Mesh, tris=None):
    pv = _pv()
    tris = mesh.boundary_triangles if tris is None else tris
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    return pv.PolyData(mesh.nodes, faces)


def setup_geometry(bcs: BoundaryConditions, arrow_fraction: float = 0.15) -> list:
    """Drawable pieces for every boundary condition: a list of dicts with
    id, kind, color, label, points (nodes), faces (PolyData or None), arrows (origins, vectors)."""
    pv = _pv()
    mesh = bcs.mesh
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    pieces = []
    forces = {it.id: bcs.item_force(it).reshape(-1, 3) for it in bcs.items if it.kind != "constraint"}
    biggest = max([np.linalg.norm(v, axis=1).max() for v in forces.values()] + [0.0])
    for it in bcs.items:
        piece = {"id": it.id, "kind": it.kind, "color": COLORS[it.kind], "label": it.label,
                 "points": mesh.nodes[it.selection.node_ids], "faces": None, "arrows": None}
        if it.kind in ("face_force", "traction", "pressure"):
            piece["faces"] = surface_polydata(mesh, it.selection.triangles(mesh))
        if it.kind != "constraint" and biggest > 0:
            fv = forces[it.id]
            nz = np.flatnonzero(np.linalg.norm(fv, axis=1) > 0)
            vectors = fv[nz] / biggest * span * arrow_fraction     # longest arrow = 15% of part size
            piece["arrows"] = (mesh.nodes[nz], vectors)
        pieces.append(piece)
    return pieces


def _new_plotter(plotter, off_screen):
    pv = _pv()
    return plotter if plotter is not None else pv.Plotter(off_screen=off_screen)


def plot_selection(mesh: Mesh, selection: Selection, plotter=None, off_screen=False,
                   screenshot=None, show=True):
    """Preview a selection: part in grey, selected nodes (and surface faces) highlighted."""
    pv = _pv()
    pl = _new_plotter(plotter, off_screen)
    pl.add_mesh(surface_polydata(mesh), color="lightgrey", opacity=0.35, show_edges=True)
    tris = selection.triangles(mesh)
    if len(tris):
        pl.add_mesh(surface_polydata(mesh, tris), color="gold", opacity=0.8, show_edges=True)
    pts = pv.PolyData(mesh.nodes[selection.node_ids])
    pl.add_mesh(pts, color="black", point_size=10, render_points_as_spheres=True)
    pl.add_text(f"{selection.label}: {len(selection)} nodes, {len(tris)} surface triangles", font_size=10)
    pl.add_axes()
    return _finish(pl, screenshot, show, off_screen)


FACE_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948",
               "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]


def _direction_name(normal):
    axis = int(np.argmax(np.abs(normal)))
    if abs(normal[axis]) > 0.999:
        return ("+" if normal[axis] > 0 else "-") + "xyz"[axis]
    return "slanted"


def plot_faces(mesh: Mesh, faces: list, plotter=None, off_screen=False, screenshot=None, show=True):
    """Every flat face in its own colour with its NUMBER written on it: pick faces by these numbers."""
    pl = _new_plotter(plotter, off_screen)
    span = np.linalg.norm(mesh.nodes.max(0) - mesh.nodes.min(0))
    for f in faces:
        # solid faces (see-through faces blend into muddy colours); rotate the view to see the others
        pl.add_mesh(surface_polydata(mesh, f.triangles), color=FACE_COLORS[(f.id - 1) % len(FACE_COLORS)],
                    show_edges=True, edge_color="#555555", line_width=0.5)
        # one call per label (together, overlapping labels hide each other); labels on hidden faces stay hidden
        pl.add_point_labels(np.array([f.center + 0.03 * span * f.normal]), [str(f.id)], font_size=26,
                            shape=None, always_visible=False, text_color="black", show_points=False)
    listing = "\n".join(f"{f.id}: faces {_direction_name(f.normal)}, {f.area:g} mm2" for f in faces)
    pl.add_text("Faces (use these numbers)\n" + listing, font_size=9, position="upper_left")
    pl.add_axes()
    return _finish(pl, screenshot, show, off_screen)


def draw_pieces(pl, pieces: list, prefix: str = "bc", tint_faces: bool = True) -> list:
    """Draw the pieces from setup_geometry() on plotter `pl`. Every actor gets a name starting with
    `prefix`, so a GUI can remove and redraw them. Returns the names used."""
    pv = _pv()
    names = []
    for piece in pieces:
        base = f"{prefix}{piece['id']}"
        if tint_faces and piece["faces"] is not None:
            pl.add_mesh(piece["faces"], color=piece["color"], opacity=0.35, name=base + "-faces", reset_camera=False)
            names.append(base + "-faces")
        pl.add_mesh(pv.PolyData(piece["points"]), color=piece["color"], point_size=11,
                    render_points_as_spheres=True, name=base + "-pts", reset_camera=False)
        names.append(base + "-pts")
        if piece["arrows"] is not None:
            origins, vectors = piece["arrows"]
            cloud = pv.PolyData(origins)
            cloud["vectors"] = vectors
            cloud.set_active_vectors("vectors")
            # arrow length = |vector| (already in mm, scaled so the largest load is 15% of the part)
            pl.add_mesh(cloud.glyph(orient="vectors", scale="vectors", factor=1.0), color=piece["color"],
                        name=base + "-arrows", reset_camera=False)
            names.append(base + "-arrows")
    return names


def plot_setup(bcs: BoundaryConditions, plotter=None, off_screen=False, screenshot=None, show=True):
    """Show the part with every support (blue points) and load (arrows, highlighted faces)."""
    pl = _new_plotter(plotter, off_screen)
    pl.add_mesh(surface_polydata(bcs.mesh), color="lightgrey", opacity=0.35, show_edges=True)
    pieces = setup_geometry(bcs)
    draw_pieces(pl, pieces)
    legend = [[f"[{p['id']}] {p['label']}", p["color"]] for p in pieces]
    if legend:
        pl.add_legend(legend, bcolor=None, size=(0.45, 0.04 * len(legend) + 0.04), loc="upper left")
    pl.add_axes()
    return _finish(pl, screenshot, show, off_screen)


def _finish(pl, screenshot, show, off_screen):
    if screenshot:
        pl.show(screenshot=screenshot, auto_close=False) if off_screen else pl.screenshot(screenshot)
    if show and not off_screen:
        pl.show()
    return pl
