# FE_tool

3D linear static stress analysis of STL parts with 10-node tetrahedra (C3D10), in Python.
Import an STL, click supports and loads onto it, pick a material, solve, and see von Mises stress
and displacement on the deformed part. Units are mm, N and MPa throughout.

There are two ways to run it: download the Windows app, or run it from the code with Python.

---

## Option 1: Download the Windows app (no Python needed)

1. Sign in to GitHub. Downloads from the Actions page only work when you're logged in.
2. Open the repo's **Actions** tab and click the latest green **Build Windows app** run.
3. Under **Artifacts**, click **FE_tool-windows** to download the zip.
4. Unzip it, open the folder and double-click **`FE_tool.exe`**. Keep the `_internal` folder next to it.

Notes:
- **"Windows protected your PC"**: the app isn't code-signed. Click **More info** and then **Run anyway**.
- **"An Application Control policy has blocked this file"**: Smart App Control is on for that PC,
  and it blocks unsigned apps. Use Option 2 instead. Don't turn Smart App Control off: it can't
  be turned back on without reinstalling Windows.
- A new app is built on every push to `main`. Each download is kept for 90 days.

---

## Option 2: Run from the code

You need **Python 3.14** (from python.org) and **Git**. See "If something goes wrong" about Python 3.15.

### First time

Open PowerShell in the folder where you want the project:

```powershell
git clone https://github.com/ChrisHaakmeester/FE_tool.git
cd FE_tool
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### Open the app

From the `FE_tool` folder:

```powershell
.venv\Scripts\python -m fe_tool
```

### Get the latest version later

```powershell
git pull
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m fe_tool
```

---

## Using the app

The main window goes through four steps, top to bottom.

1. **Part**: click **Import STL...**
   - Choose the STL file (the assignment beams are in `examples\stl\`).
   - Set **The STL is in** to the unit the file was saved in. The beam STLs are in **mm**.
     The dialog shows the part's size and warns if it looks wrong for that unit.
   - Keep the suggested **element size** (100 mm for the beams), then click **Mesh**.
     The mesh is always written in mm, as a `.inp` next to the STL.
   - **Open mesh (.inp)...** reopens a mesh you made before, without meshing again.
2. **Supports and loads**: click **Set supports and loads...**
   - Click a **Face**, a **Flat area** (just the flat part you click) or a **Point** on the part.
   - Add a fixed support, a force (N), or a pressure (MPa) to the selection.
   - **Arrows and labels** sets how loads are drawn. *Smooth* (the default) spreads arrows evenly
     over each loaded face; *At each node* shows the exact nodal forces the solver gets. You can also
     change how many arrows there are and how long, and turn the value labels and the X Y Z axes on or off.
   - **Show mesh** draws the element edges.
   - Click **Close** (green tick) when you're done. The main window lists the conditions and warns
     if the part is not held well enough.
3. **Material**: pick 316L stainless, Inconel 718, Ti-6Al-4V or 6061-T6 (wrought values). You can
   also type your own E (MPa), Poisson's ratio and yield strength (MPa).
4. **Solve**: click **Solve** (about 10 seconds for the beams). A results window opens:
   - **Result**: von Mises stress, displacement (magnitude, x, y, z) or a single stress component.
   - **Deformed shape, scale x**: displacements are scaled up so you can see them.
     **Auto** draws the largest one at 10% of the part size; **True size** uses 1.
   - Click the part to read the values at the nearest node. **Save results...** writes a `.npz`.
   - Mouse: left-drag rotates, the wheel zooms, middle-drag pans.

### Quick check with the assignment beams

Fix the face at x = 0, and put a 1000 N force downward (z = -1000) on the tip face at x = 10000.
On the Modified_Beam the tip blends into a rounded corner, so select it in **Flat area** mode.

| Beam | Material | Tip deflection | Max von Mises stress |
|---|---|---|---|
| Simple_Beam | Inconel 718 | about 5.9 mm | about 2.6 MPa, near the fixed end |
| Modified_Beam | Inconel 718 | about 7.9 mm | about 6.1 MPa, at the edge of the first hole |

---

## If something goes wrong

- Any unexpected error opens a message box and is saved, with the Python and library versions, to
  `%LOCALAPPDATA%\FE_tool\error_log.txt`. Send that file along with what you clicked.
- Use **Python 3.14** for now. Python 3.15 installs newer library versions that have not been
  checked with the app yet (GitHub's build runs a separate check on 3.15).

---

## Running the pieces from the command line

Each step can also run on its own, from the `FE_tool` folder:

```powershell
# STL -> Tet10 mesh (.inp). With no arguments it opens a small mesher window instead.
.venv\Scripts\python -m fe_tool.mesher.stl_to_inp examples\stl\Simple_Beam.STL --size 100 --stl-unit mm -o beam.inp

# Click supports and loads on the mesh; saves them to bcs.npz when the window is closed
.venv\Scripts\python -m fe_tool.bc.picker beam.inp --out bcs.npz

# Solve and print a summary (max von Mises, safety factor, reactions); -o saves the results
.venv\Scripts\python -m fe_tool.solver beam.inp bcs.npz --material "Inconel 718" -o results.npz
```

For `--material`, use one of: `"Stainless steel 316L"`, `"Inconel 718"`, `"Titanium Ti-6Al-4V"`,
`"Aluminum 6061-T6"`.

---

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Optional extras (PowerShell):

```powershell
$env:FEA_BC_GUI_TEST = "1"   # also open the windows and click in them
$env:FE_SLOW_TESTS = "1"     # also mesh and solve the two assignment beams (about 30 s)
.venv\Scripts\python -m pytest
```

---

## Building the .exe yourself

GitHub builds it automatically (see `.github/workflows/build-exe.yml`). To build it on your own PC:

```powershell
.venv\Scripts\pip install pyinstaller
.venv\Scripts\pyinstaller packaging\fe_tool.spec --noconfirm
```

The app goes to `dist\FE_tool\`; zip that whole folder to share it. Windows blocks it on a PC with
Smart App Control on (see Option 1).

---

## What's in the code

| Module | What it does |
|---|---|
| `fe_tool/app.py` | The main window (`python -m fe_tool`) |
| `fe_tool/mesher/` | STL to Tet10 Abaqus `.inp` (gmsh), and reads a `.inp` back into a `TetMesh` |
| `fe_tool/bc/` | Boundary conditions and the click-to-pick window (see `fe_tool/bc/README.md`) |
| `fe_tool/materials.py` | Material presets (`materials.json`) and the D matrix |
| `fe_tool/solver.py` | Stiffness, block Cholesky solve, nodal stresses, von Mises, safety factor |
| `fe_tool/gui/` | Import dialog and results window (Qt); material panel (Tkinter, not used by the app) |
| `packaging/` | PyInstaller recipe and the app's entry point |

The 3D views use pyqtgraph, and the solver uses numpy only (no SciPy or VTK), because Windows
Smart App Control blocks those libraries on some PCs.
