"""Write the STL files used to test the mesher.   python tests/data/make_test_stls.py [out_dir]

Each part targets something that tends to break meshers. Units are mm unless
the file name says otherwise.
  plate_hole_mm.stl     100 x 50 x 5 plate with a 20 mm hole   (curved hole, stress concentration)
  rod_mm.stl            20 mm diameter x 100 mm rod            (curved outer surface)
  tube_thin_mm.stl      50 mm OD, 2 mm wall, 200 mm long        (thin wall)
  wing_naca0012_mm.stl  NACA 0012, 100 mm chord, 300 mm span    (sharp trailing edge, aero)
  sphere_mm.stl         radius 25 mm                            (no flat faces at all)
  bracket_in.stl        the L-bracket again, in INCHES          (unit conversion)
  open_box_mm.stl       a box with one face missing             (not watertight: must fail clearly)
"""
import math
import sys
from pathlib import Path

import gmsh
import numpy as np


def _export(path, build, facet_size, curvature=True):
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(path.stem)
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", facet_size)
        # 24 facets per full circle. Off for the wing: its sharp trailing edge would demand millions of facets.
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24 if curvature else 0)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def naca0012(occ, chord=100.0, span=300.0, n=60):
    # thickness distribution with a closed (zero-thickness) trailing edge
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))        # cluster points at both edges
    t = 0.12
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    upper = [occ.addPoint(chord * xi, chord * yi, 0) for xi, yi in zip(x[::-1], yt[::-1])]
    lower = [occ.addPoint(chord * xi, -chord * yi, 0) for xi, yi in zip(x[1:-1], yt[1:-1])]
    pts = upper + lower + [upper[0]]                               # trailing edge -> top -> nose -> bottom
    # straight segments (like any STL export); a spline would overshoot the chord at the sharp trailing edge
    lines = [occ.addLine(a, b) for a, b in zip(pts[:-1], pts[1:])]
    surface = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    occ.extrude([(2, surface)], 0, 0, span)


def write_ascii_open_box(path, a=20.0):
    """A cube with its top face missing, written by hand."""
    v = np.array([[0, 0, 0], [a, 0, 0], [a, a, 0], [0, a, 0], [0, 0, a], [a, 0, a], [a, a, a], [0, a, a]])
    quads = [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]   # no top (4, 5, 6, 7)
    with open(path, "w") as f:
        f.write("solid open_box\n")
        for q in quads:
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                p = v[list(tri)]
                n = np.cross(p[1] - p[0], p[2] - p[0]); n = n / np.linalg.norm(n)
                f.write(f"facet normal {n[0]} {n[1]} {n[2]}\n outer loop\n")
                for x, y, z in p:
                    f.write(f"  vertex {x} {y} {z}\n")
                f.write(" endloop\nendfacet\n")
        f.write("endsolid open_box\n")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    _export(out / "plate_hole_mm.stl",
            lambda o: o.cut([(3, o.addBox(0, 0, 0, 100, 50, 5))], [(3, o.addCylinder(50, 25, -1, 0, 0, 7, 10))]), 5)
    _export(out / "rod_mm.stl", lambda o: o.addCylinder(0, 0, 0, 100, 0, 0, 10), 5)
    _export(out / "tube_thin_mm.stl",
            lambda o: o.cut([(3, o.addCylinder(0, 0, 0, 0, 0, 200, 25))], [(3, o.addCylinder(0, 0, -1, 0, 0, 202, 23))]), 5)
    _export(out / "wing_naca0012_mm.stl", naca0012, 5, curvature=False)
    _export(out / "sphere_mm.stl", lambda o: o.addSphere(0, 0, 0, 25), 5)

    def bracket_in(o):   # the same L-bracket as test_bracket_mm.stl, but in inches
        mm = 1 / 25.4
        a, t, L = 30 * mm, 5 * mm, 100 * mm
        o.fuse([(3, o.addBox(0, 0, 0, L, a, t))], [(3, o.addBox(0, 0, 0, L, t, a))])
    _export(out / "bracket_in.stl", bracket_in, 0.2)

    write_ascii_open_box(out / "open_box_mm.stl")
    print("wrote", ", ".join(sorted(p.name for p in out.glob("*.stl"))))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "stl")
