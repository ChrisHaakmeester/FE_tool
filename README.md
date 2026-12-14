# FE_tool

3D linear static stress analysis with 10-node tetrahedra (C3D10), in Python.

## Run it

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python -m fe_tool

The window goes through four steps:

1. **Part**: *Import STL...* asks which unit the STL was saved in (mm, cm, m, in, ft). It shows the
   part's size in that unit and in mm, and warns if the size looks wrong. The mesh is always
   written in mm. *Open mesh (.inp)* reopens a mesh you made before.
2. **Supports and loads**: click faces, flat areas or points and add fixed supports, forces or pressures.
3. **Material**: 316L, Inconel 718, Ti-6Al-4V or 6061-T6 (wrought), or type in E, Poisson's ratio and yield strength.
4. **Solve**: opens the results. The colours show von Mises stress (or displacement or a stress
   component) on the deformed shape, with the max value, the safety factor against yield, and
   click-to-read values.

Units are mm, N and MPa throughout.

## Pieces

| Module | What it does |
|---|---|
| `fe_tool/mesher/` | STL to Tet10 Abaqus `.inp` (gmsh), and reads a `.inp` back into a `TetMesh` |
| `fe_tool/bc/` | Boundary conditions and the click-to-pick window (see `fe_tool/bc/README.md`) |
| `fe_tool/materials.py` | Material presets (`materials.json`) and the D matrix |
| `fe_tool/solver.py` | Stiffness, block Cholesky solve, nodal stresses, von Mises. `python -m fe_tool.solver part.inp bcs.npz` |
| `fe_tool/gui/` | Import dialog, results window (Qt), material panel (Tkinter) |
| `fe_tool/app.py` | The main window |

## Tests

    .venv\Scripts\python -m pytest
    set FEA_BC_GUI_TEST=1   (also open windows)    set FE_SLOW_TESTS=1   (mesh and solve the assignment beams)

The 3D views use pyqtgraph, and the solver uses numpy only (no SciPy or VTK), because Windows
Smart App Control blocks those DLLs on some PCs.
