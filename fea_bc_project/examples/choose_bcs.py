"""Choose boundary conditions on an example part and SEE them.

HOW TO USE
  1. Run this file. A window opens: LEFT = the part with every face numbered,
     RIGHT = the boundary conditions you have chosen so far.
  2. Look at the numbers on the left. Edit the "YOUR CHOICES" section below
     (use the face numbers), save, and run again.
  3. Close the window when you are done looking.

(This is the "edit a list" way. For clicking on faces instead, run:  python -m fea_bc.picker examples/meshes/l_bracket.npz)

Run:   python examples/choose_bcs.py
Other: python examples/choose_bcs.py --save picture.png     (save a picture instead of opening a window)
       python examples/choose_bcs.py --faces                (just print the list of faces)
Units: mm, N, MPa.  Directions: x, y, z.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fea_bc import BoundaryConditions, load_mesh, find_faces, select_face, select_nearest

# The mesh comes IN from the meshing step. Here it is read from a file (nodes + elements).
MESH_FILE = pathlib.Path(__file__).resolve().parent / "meshes" / "l_bracket.npz"
mesh = load_mesh(MESH_FILE)
faces = find_faces(mesh)

# =====================================================================
#                          YOUR CHOICES
#  Delete a line to remove that condition. Add more lines to add more.
# =====================================================================

# Fixed supports: the face cannot move. "xyz" = fully fixed, "yz" = can still slide in x, etc.
SUPPORTS = [
    {"face": 1, "dirs": "xyz"},
]

# Forced displacements: push a face by a set distance (mm). Leave a direction out to keep it free.
DISPLACEMENTS = [
    # {"face": 3, "x": 0.5},
]

# Force on a face: the TOTAL force in newtons (fx, fy, fz), spread evenly by area.
FORCES = [
    {"face": 3, "force": (0, 0, -500)},
]

# Pressure on a face in MPa. Positive pushes INTO the part.
PRESSURES = [
    {"face": 8, "p": 0.2},
]

# Force on a single point: the node closest to "near" (x, y, z) gets the force (fx, fy, fz) in newtons.
POINT_FORCES = [
    # {"near": (30, 20, 10), "force": (0, -100, 0)},
]

# =====================================================================
#                    (nothing below needs editing)
# =====================================================================
def build():
    bcs = BoundaryConditions(mesh)
    for s in SUPPORTS:
        bcs.fix(select_face(faces, s["face"]), dirs=s["dirs"])
    for d in DISPLACEMENTS:
        bcs.constrain(select_face(faces, d["face"]), x=d.get("x"), y=d.get("y"), z=d.get("z"))
    for f in FORCES:
        bcs.face_force(select_face(faces, f["face"]), f["force"])
    for p in PRESSURES:
        bcs.pressure(select_face(faces, p["face"]), p["p"])
    for q in POINT_FORCES:
        bcs.point_force(select_nearest(mesh, q["near"]), q["force"])
    return bcs


if __name__ == "__main__":
    print(f"Part: {mesh.n_nodes} nodes, {len(mesh.elements)} tetrahedra\n")
    for f in faces:
        print(" ", f.describe())
    if "--faces" in sys.argv:
        sys.exit()

    bcs = build()
    print("\n" + bcs.summary())
    fixed_dofs, fixed_values, f_vec = bcs.build()
    print(f"\nFor the solver:  fixed_dofs {fixed_dofs.shape}, fixed_values {fixed_values.shape}, f {f_vec.shape}")

    import pyvista as pv
    from fea_bc.viz import plot_faces, plot_setup
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    pl = pv.Plotter(shape=(1, 2), off_screen=bool(save), window_size=(1500, 700))
    pl.subplot(0, 0)
    plot_faces(mesh, faces, plotter=pl, show=False)
    pl.subplot(0, 1)
    plot_setup(bcs, plotter=pl, show=False)
    pl.link_views()
    pl.camera_position = [(-70, -80, 70), (28, 8, 4), (0, 0, 1)]
    pl.show(screenshot=save) if save else pl.show()
