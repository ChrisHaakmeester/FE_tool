# PyInstaller spec for the FE_tool Windows app (one-folder build).
#   .venv\Scripts\pyinstaller packaging\fe_tool.spec --noconfirm
# Output: dist\FE_tool\FE_tool.exe  (zip the whole dist\FE_tool folder to share it)
import os
import sys

import gmsh

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
# gmsh.py loads gmsh-4.xx.dll from its own folder; in the app that is the _internal folder (".")
gmsh_dll = gmsh.libpath

a = Analysis(
    [os.path.join(SPECPATH, "run_fe_tool.py")],
    pathex=[ROOT],
    binaries=[(gmsh_dll, ".")],
    datas=[(os.path.join(ROOT, "fe_tool", "materials.json"), "fe_tool")],
    hiddenimports=["OpenGL.platform.win32", "OpenGL.arrays.numpymodule", "OpenGL.arrays.ctypesarrays",
                   "OpenGL.arrays.ctypespointers", "OpenGL.arrays.strings", "OpenGL.arrays.numbers",
                   "OpenGL.arrays.lists", "OpenGL.arrays.nones"],
    excludes=["tkinter", "matplotlib", "scipy", "pytest", "IPython", "PyQt5", "PyQt6", "PySide2",
              "vtk", "pyvista", "pandas"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FE_tool", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="FE_tool", upx=False)
