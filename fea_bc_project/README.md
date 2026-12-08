# fea_bc: boundary conditions for the FEA project

**What this module does:** takes in a mesh, lets the user click a face (or a point) and say "this is fixed" or
"this has a total force of X newtons" (also prescribed displacement and pressure), and hands the solver three arrays.
**What it does not do:** it never creates or changes a mesh. The mesh comes from the meshing step.

Units: **mm, N, MPa**. Global DOF index of node `n`, direction `d` (x=0, y=1, z=2) is `3*n + d`.

## Try it (click on faces)
```
pip install -r requirements.txt
python -m fea_bc.picker examples/meshes/l_bracket.npz
```
1. **Click a face** on the part (it turns yellow). Drag to rotate, scroll to zoom. A drag never selects anything.
2. Pick what happens to it: **Fixed support** (tick x/y/z), **Prescribed displacement**, **Force**, or **Pressure**.
   For a face, the force is the **total** force on the whole face (spread by area).
3. Press **Apply to selection**. The face is tinted (blue = fixed, orange = force, green = pressure) with markers and arrows.
4. Repeat. The **Applied** list can be edited (Delete selected / Clear all). Warnings appear live, e.g. "Under-constrained".
5. **Save for solver...** writes `fixed_dofs`, `fixed_values`, `f` to a `.npz`.
   Or from the terminal: `python -m fea_bc.picker mesh.npz --out bcs.npz`

Select **Point** instead of Face to click a single mesh node (for a fixed point or a point force).
Faces on the far side: rotate the part until you can see them, then click.

## Getting a mesh in
The module accepts any tetrahedral mesh as `Mesh(nodes, elements)`:
```python
from fea_bc import Mesh, load_mesh
mesh = Mesh(nodes, elements)                  # nodes (N,3) float, elements (M,4) int  <- from the meshing step
mesh = load_mesh("part.npz")                  # .npz with arrays 'nodes' and 'elements'
mesh = load_mesh("part.vtu")                  # or .vtk; a Gmsh .msh works too if you `pip install meshio`
```
`examples/meshes/` has two demo meshes (`l_bracket.npz`, `beam.npz`). They were made by `dev_tools/` (development only).

## Using it from Python
```python
from fea_bc.picker import run
bcs = run(mesh)                               # opens the click window, returns the conditions when it is closed
fixed_dofs, fixed_values, f = bcs.build()     # <- what goes to the solver
```
| name | shape | meaning |
|---|---|---|
| `fixed_dofs` | `(K,)` int | global dof indices that are constrained |
| `fixed_values` | `(K,)` float | imposed displacement (mm) at each of those dofs (0 for "fixed") |
| `f` | `(3N,)` float | nodal forces (N); `f.reshape(-1, 3)` gives one row per node |

Without any window (scripts, tests):
```python
from fea_bc import BoundaryConditions, find_faces, select_face
faces = find_faces(mesh)                      # flat faces, numbered 1..n
bcs = BoundaryConditions(mesh)
bcs.fix(select_face(faces, 1))                                # fixed support
bcs.constrain(select_face(faces, 2), x=0.5)                   # prescribed displacement (mm)
bcs.face_force(select_face(faces, 3), (0, 0, -500))           # TOTAL force over a face
bcs.traction(select_face(faces, 8), (0, 0, -2.0))             # force per area (MPa)
bcs.pressure(select_face(faces, 8), 0.2)                      # positive = pushes into the part
print(bcs.summary())                                          # includes warnings
```
Other ways to select: `select_plane`, `select_box`, `select_sphere`, `select_nearest`, `select_nodes`.
`python examples/choose_bcs.py` is the "edit a list of face numbers" version with a numbered-faces picture.

## Files
| file | purpose |
|---|---|
| `fea_bc/picker.py` | the click window (Qt + PyVista) |
| `fea_bc/session.py` | the click logic with no window code: pick, apply, undo, status (a GUI can reuse it) |
| `fea_bc/model.py` | `BoundaryConditions`: collects conditions, `build()`, `check()`, `summary()` |
| `fea_bc/faces.py` | groups the outside triangles into numbered flat faces |
| `fea_bc/selection.py`, `loads.py`, `mesh.py`, `io.py`, `viz.py` | selection rules, load maths, mesh container, file reading/writing, 3D drawing |
| `dev_tools/` | development only: makes the demo meshes |

## Modelling choices (mention in the report)
- A force on a face is spread **by triangle area**, 1/3 of each triangle to each of its nodes, so the sum always equals the requested total.
- Pressure acts along the outward surface normal; positive pressure pushes into the part.
- Conflicting constraints on the same node and direction are refused when you click Apply.
- The `check()` rigid-body test warns if the supports still let the part move or spin.
- Automatic faces work for parts made of **flat** faces. A curved surface splits into many tiny faces; for those, use the surface patches from the meshing step.

## Tests
```
python -m pytest tests -q                                       # 33 tests, no window needed
FEA_BC_GUI_TEST=1 python -m pytest tests/test_gui_clicks.py -q  # 4 tests with simulated mouse clicks (opens a window)
```
On Windows PowerShell:  `$env:FEA_BC_GUI_TEST=1; python -m pytest tests/test_gui_clicks.py -q`
