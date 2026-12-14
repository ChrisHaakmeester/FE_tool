"""Choose boundary conditions on one of the assignment beams by editing lists, and SEE them.

HOW TO USE
  1. Run this file. It meshes the beam (first time only), prints its numbered faces and opens a
     window showing them with the conditions below.
  2. Edit the "YOUR CHOICES" section (use the face numbers), save, and run again.

(This is the "edit a list" way. To click on faces instead:
     python -m fe_tool.bc.picker examples/meshes/Simple_Beam.inp )

Run:   python examples/choose_bcs.py                 (Simple_Beam)
       python examples/choose_bcs.py Modified_Beam   (the tapered beam with 4 holes)
Other: --faces   just print the list of faces       --save picture.png   save a picture instead
Units: mm, N, MPa.  Directions: x, y, z.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fe_tool.bc import BoundaryConditions, load_mesh, find_faces, select_face, select_nearest, select_plane

HERE = Path(__file__).resolve().parent
BEAM = next((a for a in sys.argv[1:] if not a.startswith("--") and not a.endswith(".png")), "Simple_Beam")
ELEMENT_SIZE = 100.0                                    # mm

# =====================================================================
#                          YOUR CHOICES
#  Delete a line to remove that condition. Add more lines to add more.
#  Both beams: face 1 is the root end (x = 0).
# =====================================================================

# Fixed supports: the face cannot move. "xyz" = fully fixed, "yz" = can still slide in x, etc.
SUPPORTS = [
    {"face": 1, "dirs": "xyz"},
]

# Forced displacements: push a face by a set distance (mm). Leave a direction out to keep it free.
DISPLACEMENTS = [
    # {"face": 3, "x": 0.5},
]

# Force on a face: the TOTAL force in newtons (fx, fy, fz), spread over the face by area.
FORCES = [
    # {"face": 3, "force": (0, 0, -1000)},             # Simple_Beam: face 3 is the tip end (x = 10000)
]

# Force on the flat tip end, found by position (works for both beams; on Modified_Beam the tip
# blends into a rounded corner, so it is not a face of its own).
TIP_FORCE = (0, 0, -1000)                               # set to None to leave it out

# Pressure on a face in MPa. Positive pushes INTO the part.
PRESSURES = [
    # {"face": 4, "p": 0.001},
]

# Force on a single point: the node closest to "near" (x, y, z) gets the force (fx, fy, fz) in newtons.
POINT_FORCES = [
    # {"near": (10000, 0, 150), "force": (0, -100, 0)},
]

# =====================================================================
#                    (nothing below needs editing)
# =====================================================================
def get_mesh():
    inp = HERE / "meshes" / f"{BEAM}.inp"
    if not inp.exists():
        from fe_tool.mesher.stl_to_inp import run
        inp.parent.mkdir(exist_ok=True)
        run(str(HERE / "stl" / f"{BEAM}.STL"), ELEMENT_SIZE, "mm", "mm", str(inp))
    return load_mesh(inp)


def build(mesh, faces):
    bcs = BoundaryConditions(mesh)
    for s in SUPPORTS:
        bcs.fix(select_face(faces, s["face"]), dirs=s["dirs"])
    for d in DISPLACEMENTS:
        bcs.constrain(select_face(faces, d["face"]), x=d.get("x"), y=d.get("y"), z=d.get("z"))
    for f in FORCES:
        bcs.face_force(select_face(faces, f["face"]), f["force"])
    if TIP_FORCE is not None:
        x_tip = mesh.nodes[:, 0].max()
        bcs.face_force(select_plane(mesh, "x", x_tip), TIP_FORCE, label=f"Total force {TIP_FORCE} N: tip end")
    for p in PRESSURES:
        bcs.pressure(select_face(faces, p["face"]), p["p"])
    for q in POINT_FORCES:
        bcs.point_force(select_nearest(mesh, q["near"]), q["force"])
    return bcs


if __name__ == "__main__":
    mesh = get_mesh()
    faces = find_faces(mesh)
    print(f"{BEAM}: {mesh.n_nodes} nodes, {mesh.n_elements} Tet10 elements\n")
    for f in faces:
        print(" ", f.describe())
    if "--faces" in sys.argv:
        sys.exit()

    bcs = build(mesh, faces)
    print("\n" + bcs.summary())
    fixed_dofs, fixed_values, f_vec = bcs.build()
    print(f"\nFor the solver:  fixed_dofs {fixed_dofs.shape}, fixed_values {fixed_values.shape}, f {f_vec.shape}")

    from fe_tool.bc.viz import show_setup
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    show_setup(bcs, faces, title=f"{BEAM}: boundary conditions", screenshot=save)
