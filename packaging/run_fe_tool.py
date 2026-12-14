"""Entry point for the packaged app (PyInstaller).

    FE_tool.exe                                   open the main window
    FE_tool.exe --selftest part.STL out_folder    mesh, solve (fixed at x=min, 1000 N down at x=max),
                                                  draw the results, save selftest.txt + .png, exit
"""
import sys

from fe_tool.app import main


def selftest(stl, out):
    import os
    import traceback
    os.makedirs(out, exist_ok=True)
    report = os.path.join(out, "selftest.txt")
    try:
        from fe_tool.bc import BoundaryConditions, select_plane
        from fe_tool.bc.viz import qt_app
        from fe_tool.gui.results_view import ResultsWindow
        from fe_tool.materials import Material
        from fe_tool.mesher import read_inp, run
        from fe_tool.solver import solve
        lines = []
        inp = os.path.join(out, "selftest.inp")
        run(stl, 100.0, "mm", "mm", inp, log=lines.append)
        mesh = read_inp(inp)
        bcs = BoundaryConditions(mesh)
        bcs.fix(select_plane(mesh, "x", mesh.nodes[:, 0].min()))
        bcs.face_force(select_plane(mesh, "x", mesh.nodes[:, 0].max()), (0, 0, -1000.0))
        result = solve(mesh, Material.preset("in718"), bcs)
        drawing = "results window drawn"
        try:                                        # a build server may have no usable OpenGL
            app = qt_app()
            window = ResultsWindow(result, "self test")
            window.show()
            for _ in range(10):
                app.processEvents()
            window.grab().save(os.path.join(out, "selftest.png"))
            window.close()
        except Exception as err:
            drawing = f"WARNING: could not draw the results window here: {err}"
        lines.append(drawing)
        with open(report, "w") as f:
            f.write("OK\n" + "\n".join(lines) + "\n" + result.summary() + "\n")
        return 0
    except Exception:
        with open(report, "w") as f:
            f.write("FAILED\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2], sys.argv[3]))
    sys.exit(main())
