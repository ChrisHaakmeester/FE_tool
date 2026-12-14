# fe_tool.bc: boundary conditions on a 10-node tetrahedral mesh

**What this module does:** takes in the mesh the mesher made, lets the user click a face (or a point) and say "this is fixed" or "this has a total force of X newtons" (also prescribed displacement and pressure), and hands the solver three arrays.
**What it does not do:** it never creates or changes a mesh.

Units: **mm, N, MPa**. Global DOF index of node `n`, direction `d` (x=0, y=1, z=2) is `3*n + d`. Every node counts, mid-side nodes included.

## Try it (click on faces)
```
python examples/choose_bcs.py --faces                       # meshes Simple_Beam once, lists its faces
python -m fe_tool.bc.picker examples/meshes/Simple_Beam.inp
```
1. **Click a face** on the part (it turns yellow). Left-drag rotates, the wheel zooms, middle-drag pans. A drag never selects anything.
2. Pick what happens to it: **Fixed support** (tick x/y/z), **Prescribed displacement**, **Force**, or **Pressure**. For a face, the force is the **total** force on the whole selection, spread by area.
3. Press **Apply to selection**. The face is tinted (blue = fixed, orange = force, green = pressure), with dots and load lines.
4. Repeat. The **Applied** list can be edited (Delete selected / Clear all). Warnings appear live, e.g. "Under-constrained".
5. **Save for solver...** writes `fixed_dofs`, `fixed_values`, `f` to a `.npz`. Or from the terminal: `python -m fe_tool.bc.picker part.inp --out bcs.npz`

Three ways to select:
- **Face**: the whole face. Faces are the mesher's surfaces (`SURF_k` in the `.inp`), split only at sharp creases, so a hole is one face.
- **Flat area**: only the connected flat region around the click. Use it when a flat face blends into a rounded corner with no crease, so it is not a face of its own. Example: the tip end of `Modified_Beam`.
- **Point**: one mesh node (corner or mid-side), for a fixed point or a point force.

## Getting a mesh in
```python
from fe_tool.bc import load_mesh
mesh = load_mesh("part.inp")      # the mesher's output: TetMesh with named surfaces
```
`fe_tool.sample_meshes` builds simple Tet10 boxes in code, for tests and hand-calculation checks.

## Using it from Python
```python
from fe_tool.bc.picker import run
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
from fe_tool.bc import BoundaryConditions, find_faces, select_face, select_plane
faces = find_faces(mesh)                                      # numbered like SURF_k in the .inp
bcs = BoundaryConditions(mesh)
bcs.fix(select_face(faces, 1))                                # fixed support
bcs.face_force(select_plane(mesh, "x", 10000), (0, 0, -1000)) # TOTAL force over the nodes on a plane
bcs.pressure(select_face(faces, 4), 0.2)                      # MPa, positive = pushes into the part
print(bcs.summary())                                          # includes warnings
```
Other ways to select: `select_box`, `select_sphere`, `select_nearest`, `select_nodes`. `python examples/choose_bcs.py` is the "edit a list of face numbers" version.

## Files
| file | purpose |
|---|---|
| `picker.py` | the click window (Qt + pyqtgraph) |
| `session.py` | the click logic with no window code: ray pick, apply, undo, status |
| `model.py` | `BoundaryConditions`: collects conditions, `build()`, `check()`, `summary()` |
| `faces.py` | the numbered faces (from the mesher's surfaces) and the flat-area pick |
| `loads.py` | surface loads -> nodal forces on 6-node triangles |
| `selection.py`, `io.py`, `viz.py` | selection rules, file reading/writing, 3D drawing |

## Modelling choices (mention in the report)
- **Consistent loads on Tet10 faces.** A uniform load on a 6-node triangle puts **zero** force on the 3 corner nodes and 1/3 of the triangle's load on each mid-side node (the integrals of the quadratic shape functions). An even split over the corners is only right for linear (3-node) triangles. The total always equals the requested force.
- A force on a face is spread **by area** (a uniform traction). Pressure acts along the outward normal; positive pressure pushes into the part.
- A fixed face fixes **all** its nodes, mid-side nodes too.
- Conflicting constraints on the same node and direction are refused when you click Apply.
- The `check()` rigid-body test warns if the supports still let the part move or spin.

## Why pyqtgraph and not PyVista
PyVista uses VTK, whose DLLs Windows Smart App Control blocks on some PCs, the developer's included. pyqtgraph is pure Python and draws through the system OpenGL driver, so it runs wherever Qt runs. Clicking is a ray cast in numpy (`PickerSession.ray_hit`), so it is tested without a window.

## Tests
```
python -m pytest tests/test_bc.py tests/test_bc_session.py -q        # no window needed
FEA_BC_GUI_TEST=1 python -m pytest tests/test_bc_gui_clicks.py -q    # real mouse clicks in a window
```
On Windows PowerShell:  `$env:FEA_BC_GUI_TEST=1; python -m pytest tests/test_bc_gui_clicks.py -q`
