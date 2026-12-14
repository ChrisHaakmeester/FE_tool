"""
stl_to_inp.py  -  STL -> quadratic tetrahedral (Tet10) mesh -> Abaqus .inp

Pipeline
  1. Read STL (surface triangles only).
  2. Split the surface into patches with a feature angle (gmsh classifySurfaces),
     so flat faces / distinct regions become separately selectable surfaces.
  3. Remesh the surface and fill the volume with Tet10 elements (gmsh).
  4. Reorder nodes to Abaqus C3D10 convention, check positive volumes.
  5. Write an Abaqus-style input file:
        *NODE                         node coordinates            (output 1)
        *ELEMENT, TYPE=C3D10          element connectivity        (output 2)
        *NSET / *ELSET / *SURFACE     boundary patches            (output 3)

Run with no arguments for the GUI, or from the command line:
    python -m fe_tool.mesher.stl_to_inp part.stl --size 5 --stl-unit mm --out-unit mm -o part.inp

To read the result back:  fe_tool.mesher.inp.read_inp("part.inp") -> TetMesh (0-based).
"""

import argparse
import math
import os
import sys

import numpy as np
import gmsh

# Length of one unit in metres
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}

GMSH_TET10 = 11   # gmsh element type codes
GMSH_TRI6 = 9

# Abaqus C3D10 node order (0-based):
#   corners 0,1,2,3 then mid-side nodes on edges
#   (0,1) (1,2) (2,0) (0,3) (1,3) (2,3)
ABQ_TET10_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]

# Abaqus C3D10 face numbering, by corner nodes (0-based)
ABQ_TET_FACES = {"S1": (0, 1, 2), "S2": (0, 3, 1), "S3": (1, 3, 2), "S4": (2, 3, 0)}


class StlError(ValueError):
    """The STL cannot be meshed. The message says why, in words a user can act on."""


# ----------------------------------------------------------------------------
# Reading and checking the STL before gmsh sees it
# ----------------------------------------------------------------------------
def read_stl(path):
    """(T, 3, 3) float array: the 3 corners of each triangle. Reads binary and ASCII STL."""
    data = open(path, "rb").read()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if len(data) == 84 + 50 * n:                      # binary: the size matches the triangle count
            rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, dtype=rec, count=n, offset=84)["v"].astype(float)
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise StlError(f"{os.path.basename(path)} is not a valid STL file (neither binary nor text)") from None
    v = [line.split()[1:4] for line in text.splitlines() if line.strip().lower().startswith("vertex")]
    if len(v) % 3:
        raise StlError(f"{os.path.basename(path)}: the text STL is cut off (vertex count is not a multiple of 3)")
    return np.array(v, dtype=float).reshape(-1, 3, 3)


def stl_bounds(path, stl_unit="mm", out_unit="mm"):
    """(lo, hi) corners of the STL's bounding box, converted from stl_unit to out_unit."""
    v = read_stl(path).reshape(-1, 3) * (UNITS[stl_unit] / UNITS[out_unit])
    return v.min(axis=0), v.max(axis=0)


def suggest_element_size(dims):
    """A starting element size for a part with bounding-box dimensions `dims`: about 1500 cubes of
    that size fill the box (roughly 10 000 Tet10 elements for a solid part, a few seconds to solve),
    but no bigger than the thinnest dimension. Rounded down to 1, 2 or 5 x a power of ten."""
    dims = np.asarray(dims, float)
    target = min((np.prod(dims) / 1500.0) ** (1 / 3), dims[dims > 0].min())
    power = 10.0 ** math.floor(math.log10(target))
    return max(m for m in (1, 2, 5, 10) if m * power <= target * (1 + 1e-9)) * power


def units_warning(dims, unit="mm"):
    """A warning if a part with these dimensions (in `unit`) looks the wrong size, i.e. the STL's
    unit was probably chosen wrongly. None if the size is plausible (1 mm to 50 m)."""
    longest_mm = float(np.max(dims)) * UNITS[unit] / UNITS["mm"]
    if longest_mm < 1.0:
        return (f"The part is only {longest_mm:.3g} mm long. Check the STL unit: a file saved in "
                f"metres or inches but read as mm comes out this small.")
    if longest_mm > 50000.0:
        return (f"The part is {longest_mm / 1000:.3g} m long. Check the STL unit: a file saved in "
                f"mm but read as metres or inches comes out this large.")
    return None


def check_stl(path):
    """Raise StlError unless the STL is a closed surface that can be filled with elements.
    Returns (number of triangles, enclosed volume in STL units^3)."""
    name = os.path.basename(path)
    tris = read_stl(path)
    if len(tris) == 0:
        raise StlError(f"{name} has no triangles")
    pts = tris.reshape(-1, 3)
    span = np.linalg.norm(pts.max(0) - pts.min(0))
    # STL stores every corner separately; merge corners that are the same point
    _, ids = np.unique(np.round(pts / (span * 1e-9)), axis=0, return_inverse=True)
    t = ids.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]   # drop zero-area slivers
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    n_open, n_multi = int((counts == 1).sum()), int((counts > 2).sum())
    if n_open or n_multi:
        msg = [f"{name} is not a closed surface, so the inside cannot be filled with elements."]
        if n_open:
            where = pts[np.flatnonzero(ids == uniq[counts == 1][0, 0])[0]]
            msg.append(f"It has {n_open} open edge(s) (a hole in the skin), e.g. near "
                       f"({where[0]:.4g}, {where[1]:.4g}, {where[2]:.4g}).")
        if n_multi:
            msg.append(f"It has {n_multi} edge(s) shared by more than 2 triangles (touching or overlapping bodies).")
        msg.append("Repair it in the CAD program (export a single solid body) or with a mesh-repair tool.")
        raise StlError(" ".join(msg))
    volume = abs(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()) / 6.0
    return len(tris), volume


# ----------------------------------------------------------------------------
# gmsh -> Abaqus node ordering
# ----------------------------------------------------------------------------
def gmsh_to_abaqus_tet10_perm():
    """Permutation p such that abaqus_nodes = gmsh_nodes[p].
    Derived from gmsh's own reference-element coordinates so it can't silently
    go wrong if gmsh changes its convention."""
    _, _, _, n, ref, _ = gmsh.model.mesh.getElementProperties(GMSH_TET10)
    ref = np.asarray(ref).reshape(n, 3)
    perm = [0, 1, 2, 3]
    for a, b in ABQ_TET10_EDGES:
        mid = 0.5 * (ref[a] + ref[b])
        perm.append(int(np.argmin(np.linalg.norm(ref - mid, axis=1))))
    if sorted(perm) != list(range(10)):
        raise RuntimeError(f"Could not map gmsh Tet10 ordering: {perm}")
    return np.array(perm)


# ----------------------------------------------------------------------------
# Meshing
# ----------------------------------------------------------------------------
def mesh_stl(stl_path, elem_size, scale, feature_angle_deg=40.0, log=print,
             show_gui=False):
    """Mesh an STL into Tet10.

    elem_size : target element size in OUTPUT units
    scale     : multiply STL coordinates by this to get OUTPUT units

    Returns dict with
      nodes    (N,3) float  - coordinates in output units, row i = node i+1
      elements (E,10) int   - 1-based node ids, Abaqus C3D10 order
      patches  {patch_id: dict(faces=[(elem_id, 'S#'), ...], nodes=set, area, centroid, normal)}
      quality  (E,) float   - scaled Jacobian of each element (1 = perfect)
    """
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("part")
        log(f"Reading {stl_path}")
        gmsh.merge(stl_path)

        # Mesh in STL units, scale the coordinates afterwards.
        h = elem_size / scale

        # Split surface into patches by feature angle and build a geometry
        # that gmsh can remesh (same approach as gmsh tutorial t13).
        angle = math.radians(feature_angle_deg)
        gmsh.model.mesh.classifySurfaces(angle, True, True, math.pi)
        gmsh.model.mesh.createGeometry()

        surfs = gmsh.model.getEntities(2)
        log(f"Surface split into {len(surfs)} patch(es) at {feature_angle_deg:g} deg")
        loop = gmsh.model.geo.addSurfaceLoop([s[1] for s in surfs])
        gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)        # Delaunay
        gmsh.option.setNumber("Mesh.Optimize", 1)
        # Netgen's optimizer removes most flat "sliver" elements (tested: thin tube
        # min quality 0.016 -> 0.22, plate hole 0.035 -> 0.32) for ~1.5x the time.
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)       # quadratic
        # Put mid-side nodes on straight edges. STL facets are flat, and this
        # avoids distorted/inverted Tet10s from surface reparametrization.
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)

        log(f"Meshing (element size {elem_size:g} output units = {h:g} STL units)...")
        gmsh.model.mesh.generate(3)

        # ---- nodes: renumber gmsh tags -> 1..N ------------------------------
        tags, coords, _ = gmsh.model.mesh.getNodes()
        coords = coords.reshape(-1, 3) * scale
        order = np.argsort(tags)
        tags, coords = tags[order], coords[order]
        tag_to_id = {int(t): i + 1 for i, t in enumerate(tags)}

        # ---- elements ------------------------------------------------------
        etags, enodes = gmsh.model.mesh.getElementsByType(GMSH_TET10)
        if len(enodes) == 0:
            raise StlError("gmsh could not fill the part with elements. Check that the STL is a single "
                           "closed solid, or try a smaller element size.")
        # Scaled Jacobian quality, 1 = perfect, near 0 = flat sliver
        quality = np.asarray(gmsh.model.mesh.getElementQualities(etags, "minSICN"))
        enodes = enodes.reshape(-1, 10)[:, gmsh_to_abaqus_tet10_perm()]
        elements = np.vectorize(tag_to_id.get)(enodes).astype(np.int64)

        # ---- boundary triangles per patch ---------------------------------
        patch_tris = {}
        for dim, stag in surfs:
            types, _, tnodes = gmsh.model.mesh.getElements(dim, stag)
            for t, tn in zip(types, tnodes):
                if t == GMSH_TRI6:
                    tri = np.vectorize(tag_to_id.get)(tn.reshape(-1, 6))
                    patch_tris[int(stag)] = tri
        if show_gui:
            gmsh.fltk.run()
    finally:
        gmsh.finalize()

    elements, n_flipped = fix_orientation(coords, elements)
    if n_flipped:
        log(f"Reoriented {n_flipped} element(s) to positive volume")

    patches = merge_patches(build_surfaces(coords, elements, patch_tris),
                            coords, elements, feature_angle_deg)
    return {"nodes": coords, "elements": elements, "patches": patches,
            "quality": quality}


def tet_volumes(nodes, elements):
    c = nodes[elements[:, :4] - 1]
    return np.einsum("ij,ij->i", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]),
                     c[:, 3] - c[:, 0]) / 6.0


def fix_orientation(nodes, elements):
    """Abaqus needs positive volume: (x2-x1)x(x3-x1).(x4-x1) > 0."""
    vol = tet_volumes(nodes, elements)
    bad = vol < 0
    if bad.any():
        # swap corners 1<->2 (0-based); edges (0,1)<->(0,2) and (1,3)<->(2,3)
        swap = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]
        elements = elements.copy()
        elements[bad] = elements[bad][:, swap]
    return elements, int(bad.sum())


def build_surfaces(nodes, elements, patch_tris):
    """Map each boundary triangle to (element id, Abaqus face S1..S4)."""
    face_lookup = {}
    for e, conn in enumerate(elements):
        for fname, (a, b, c) in ABQ_TET_FACES.items():
            key = tuple(sorted((conn[a], conn[b], conn[c])))
            face_lookup.setdefault(key, []).append((e + 1, fname))

    patches = {}
    for pid, tris in sorted(patch_tris.items()):
        faces, nset = [], set()
        area, wcent, wnorm = 0.0, np.zeros(3), np.zeros(3)
        for tri in tris:
            key = tuple(sorted(tri[:3]))
            hits = face_lookup.get(key)
            if not hits or len(hits) != 1:
                raise RuntimeError(f"Boundary triangle {key} in patch {pid} "
                                   f"matched {len(hits or [])} element faces")
            eid, fname = hits[0]
            faces.append((eid, fname))
            nset.update(int(n) for n in tri)
            # outward normal from the element face ordering
            conn = elements[eid - 1]
            p = nodes[[conn[i] - 1 for i in ABQ_TET_FACES[fname]]]
            # Abaqus face node order gives an inward right-hand normal for a
            # positive-volume element, so negate to get the outward normal.
            n = -np.cross(p[1] - p[0], p[2] - p[0])
            a = 0.5 * np.linalg.norm(n)
            area += a
            wcent += a * p.mean(axis=0)
            wnorm += 0.5 * n
        patches[pid] = {"faces": faces, "nodes": nset, "area": area,
                        "wcent": wcent, "wnorm": wnorm}
    return patches


def merge_patches(patches, nodes, elements, feature_angle_deg):
    """gmsh cuts surfaces into pieces it can parametrize: a hole wall or a
    cylinder into halves, an L-shaped end cap into two. Join neighbouring
    pieces again when the surface is smooth where they meet, i.e. every pair of
    triangles across the shared edge differs by less than the feature angle.
    So faces end up separated only by creases sharper than the feature angle.
    Then renumber 1..K."""
    ids = list(patches)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # outward unit normal of every boundary face, and the patches on each corner edge
    edge_sides = {}
    for pid, p in patches.items():
        for eid, fname in p["faces"]:
            corner = [int(elements[eid - 1][i]) for i in ABQ_TET_FACES[fname]]
            a, b, c = nodes[np.array(corner) - 1]
            n = -np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            for u, v in ((0, 1), (1, 2), (2, 0)):
                edge = (min(corner[u], corner[v]), max(corner[u], corner[v]))
                edge_sides.setdefault(edge, []).append((pid, n))

    # sharpest crease (smallest cosine) along the seam between each pair of patches
    seam_cos = {}
    for sides in edge_sides.values():
        if len(sides) == 2 and sides[0][0] != sides[1][0]:
            (pa, na), (pb, nb) = sides
            key = (min(pa, pb), max(pa, pb))
            seam_cos[key] = min(seam_cos.get(key, 1.0), float(na @ nb))

    cos_tol = math.cos(math.radians(feature_angle_deg))
    for (a, b), c in seam_cos.items():
        if c > cos_tol:
            parent[find(b)] = find(a)

    groups = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)

    merged = {}
    for new_id, members in enumerate(sorted(groups.values()), start=1):
        faces, nodes = [], set()
        area, wcent, wnorm = 0.0, np.zeros(3), np.zeros(3)
        for m in members:
            p = patches[m]
            faces += p["faces"]
            nodes |= p["nodes"]
            area += p["area"]
            wcent += p["wcent"]
            wnorm += p["wnorm"]
        nn = np.linalg.norm(wnorm)
        merged[new_id] = {
            "faces": faces, "nodes": nodes, "area": area,
            "centroid": wcent / area if area else wcent,
            "normal": wnorm / nn if nn > 1e-30 else wnorm,
        }
    return merged


# ----------------------------------------------------------------------------
# Abaqus .inp writer
# ----------------------------------------------------------------------------
def _write_id_list(f, ids, per_line=16):
    ids = sorted(ids)
    for i in range(0, len(ids), per_line):
        f.write(", ".join(str(x) for x in ids[i:i + per_line]) + "\n")


def write_inp(path, mesh, title="", units=""):
    nodes, elements, patches = mesh["nodes"], mesh["elements"], mesh["patches"]
    with open(path, "w") as f:
        f.write("*HEADING\n")
        f.write(f"{title}\n")
        f.write(f"** Generated by stl_to_inp.py   length unit: {units}\n")
        f.write(f"** {len(nodes)} nodes, {len(elements)} C3D10 elements, "
                f"{len(patches)} surface patches\n")
        f.write("**\n** Surface patches (area, centroid, average outward normal):\n")
        for pid, p in patches.items():
            c, n = p["centroid"], p["normal"]
            f.write(f"**   SURF_{pid}: area={p['area']:.6g}  "
                    f"centroid=({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g})  "
                    f"normal=({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f})\n")
        f.write("**\n")

        f.write("*NODE, NSET=ALL_NODES\n")
        for i, (x, y, z) in enumerate(nodes, start=1):
            f.write(f"{i:d}, {x:.10e}, {y:.10e}, {z:.10e}\n")

        f.write("*ELEMENT, TYPE=C3D10, ELSET=ALL_ELEMENTS\n")
        for i, conn in enumerate(elements, start=1):
            f.write(f"{i:d}, " + ", ".join(str(int(n)) for n in conn) + "\n")

        # Node set per patch (for displacement BCs), plus all boundary nodes
        all_surf_nodes = set()
        for pid, p in patches.items():
            f.write(f"*NSET, NSET=SURF_{pid}_NODES\n")
            _write_id_list(f, p["nodes"])
            all_surf_nodes |= p["nodes"]
        f.write("*NSET, NSET=EXTERIOR_NODES\n")
        _write_id_list(f, all_surf_nodes)

        # Element-based surface per patch (for pressure / traction loads):
        # one elset per face number, then *SURFACE lists (elset, face).
        for pid, p in patches.items():
            by_face = {}
            for eid, fname in p["faces"]:
                by_face.setdefault(fname, []).append(eid)
            for fname, eids in sorted(by_face.items()):
                f.write(f"*ELSET, ELSET=_SURF_{pid}_{fname}\n")
                _write_id_list(f, eids)
            f.write(f"*SURFACE, TYPE=ELEMENT, NAME=SURF_{pid}\n")
            for fname in sorted(by_face):
                f.write(f"_SURF_{pid}_{fname}, {fname}\n")

        f.write("*SURFACE, TYPE=ELEMENT, NAME=EXTERIOR\n")
        for pid in patches:
            f.write(f"SURF_{pid}\n")


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def run(stl, size, stl_unit, out_unit, out_path=None, angle=40.0, log=print,
        show_gui=False):
    scale = UNITS[stl_unit] / UNITS[out_unit]
    out_path = out_path or os.path.splitext(stl)[0] + ".inp"
    n_tris, stl_volume = check_stl(stl)
    stl_volume *= scale ** 3
    log(f"STL: {n_tris} triangles, closed surface, volume {stl_volume:.6g} {out_unit}^3")
    lo, hi = stl_bounds(stl, stl_unit, out_unit)
    dims = hi - lo
    log(f"Part size: {dims[0]:.6g} x {dims[1]:.6g} x {dims[2]:.6g} {out_unit} "
        f"(STL read as {stl_unit})")
    warning = units_warning(dims, out_unit)
    if warning:
        log(f"  WARNING: {warning}")
    mesh = mesh_stl(stl, size, scale, angle, log=log, show_gui=show_gui)
    vol = tet_volumes(mesh["nodes"], mesh["elements"])
    change = 100 * (vol.sum() - stl_volume) / stl_volume
    mesh["stl_volume"] = stl_volume
    log(f"{len(mesh['nodes'])} nodes, {len(mesh['elements'])} C3D10 elements, "
        f"{len(mesh['patches'])} surface patches")
    log(f"Total volume {vol.sum():.6g} {out_unit}^3 ({change:+.2f}% vs the STL), "
        f"min element volume {vol.min():.3g}")
    if abs(change) > 0.5:
        log("  Note: the mesh is coarser than the STL facets on curved surfaces, so it cuts corners. "
            "A smaller element size follows curves more closely.")
    q = mesh["quality"]
    log(f"Element quality (scaled Jacobian, 1 = perfect): min {q.min():.3f}, "
        f"{int((q < 0.1).sum())} element(s) below 0.1")
    if (q < 0.1).any():
        log("  Note: elements below 0.1 are very flat and can make stresses there inaccurate. "
            "Sharp edges (e.g. a trailing edge) cause them; a smaller element size helps.")
    for pid, p in mesh["patches"].items():
        c, n = p["centroid"], p["normal"]
        log(f"  SURF_{pid}: {len(p['faces'])} faces, area {p['area']:.4g}, "
            f"centroid ({c[0]:.3g}, {c[1]:.3g}, {c[2]:.3g}), "
            f"normal ({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f})")
    write_inp(out_path, mesh, title=os.path.basename(stl), units=out_unit)
    log(f"Wrote {out_path}")
    return mesh, out_path


def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("STL -> Abaqus Tet10 mesh")
    frm = ttk.Frame(root, padding=10)
    frm.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    stl_var = tk.StringVar()
    out_var = tk.StringVar()
    size_var = tk.StringVar(value="5")
    angle_var = tk.StringVar(value="40")
    stl_unit = tk.StringVar(value="mm")
    out_unit = tk.StringVar(value="mm")
    view_var = tk.BooleanVar(value=False)

    def pick_stl():
        p = filedialog.askopenfilename(filetypes=[("STL files", "*.stl"), ("All", "*.*")])
        if p:
            stl_var.set(p)
            out_var.set(os.path.splitext(p)[0] + ".inp")

    def pick_out():
        p = filedialog.asksaveasfilename(defaultextension=".inp",
                                         filetypes=[("Abaqus input", "*.inp")])
        if p:
            out_var.set(p)

    r = 0
    ttk.Label(frm, text="STL file").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=stl_var, width=55).grid(row=r, column=1, columnspan=2, sticky="ew")
    ttk.Button(frm, text="Browse...", command=pick_stl).grid(row=r, column=3)
    r += 1
    ttk.Label(frm, text="STL is in").grid(row=r, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=stl_unit, values=list(UNITS), width=6,
                 state="readonly").grid(row=r, column=1, sticky="w")
    r += 1
    ttk.Label(frm, text="Output units").grid(row=r, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=out_unit, values=list(UNITS), width=6,
                 state="readonly").grid(row=r, column=1, sticky="w")
    r += 1
    ttk.Label(frm, text="Element size (output units)").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=size_var, width=10).grid(row=r, column=1, sticky="w")
    r += 1
    ttk.Label(frm, text="Feature angle for surfaces (deg)").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=angle_var, width=10).grid(row=r, column=1, sticky="w")
    r += 1
    ttk.Label(frm, text="Output .inp").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=out_var, width=55).grid(row=r, column=1, columnspan=2, sticky="ew")
    ttk.Button(frm, text="Browse...", command=pick_out).grid(row=r, column=3)
    r += 1
    ttk.Checkbutton(frm, text="Open mesh in gmsh viewer when done",
                    variable=view_var).grid(row=r, column=1, columnspan=2, sticky="w")
    r += 1
    log_box = tk.Text(frm, height=16, width=90)
    log_box.grid(row=r + 1, column=0, columnspan=4, sticky="nsew", pady=(8, 0))
    frm.rowconfigure(r + 1, weight=1)
    frm.columnconfigure(1, weight=1)

    def log(msg):
        log_box.insert("end", msg + "\n")
        log_box.see("end")
        root.update()

    def go():
        try:
            stl = stl_var.get()
            if not os.path.isfile(stl):
                raise ValueError("Choose an STL file first")
            size = float(size_var.get())
            angle = float(angle_var.get())
            if size <= 0:
                raise ValueError("Element size must be positive")
            btn.state(["disabled"])
            run(stl, size, stl_unit.get(), out_unit.get(), out_var.get() or None,
                angle, log=log, show_gui=view_var.get())
        except Exception as e:
            log(f"ERROR: {e}")
            messagebox.showerror("Meshing failed", str(e))
        finally:
            btn.state(["!disabled"])

    btn = ttk.Button(frm, text="Mesh and export", command=go)
    btn.grid(row=r, column=0, sticky="w", pady=(8, 0))
    root.mainloop()


def main():
    if len(sys.argv) == 1:
        gui()
        return
    ap = argparse.ArgumentParser(description="STL -> Tet10 mesh -> Abaqus .inp")
    ap.add_argument("stl")
    ap.add_argument("--size", type=float, required=True,
                    help="target element size, in output units")
    ap.add_argument("--stl-unit", default="mm", choices=UNITS)
    ap.add_argument("--out-unit", default="mm", choices=UNITS)
    ap.add_argument("--angle", type=float, default=40.0,
                    help="feature angle (deg) used to split surface patches")
    ap.add_argument("-o", "--output")
    ap.add_argument("--view", action="store_true", help="open gmsh viewer")
    a = ap.parse_args()
    try:
        run(a.stl, a.size, a.stl_unit, a.out_unit, a.output, a.angle,
            show_gui=a.view)
    except (StlError, FileNotFoundError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
