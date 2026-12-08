"""Write a test STL: L-shaped bracket, 100 mm long, legs 30 x 30 mm, 5 mm thick
(extruded along x). Units: mm."""
import numpy as np

L, A, t = 100.0, 30.0, 5.0
# L cross-section in the y-z plane, counter-clockwise
poly = np.array([[0, 0], [A, 0], [A, t], [t, t], [t, A], [0, A]], float)


def tri(f, a, b, c):
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    f.write(f"  facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n    outer loop\n")
    for p in (a, b, c):
        f.write(f"      vertex {p[0]:e} {p[1]:e} {p[2]:e}\n")
    f.write("    endloop\n  endfacet\n")


def P(x, yz):
    return np.array([x, yz[0], yz[1]])


with open("test_bracket_mm.stl", "w") as f:
    f.write("solid bracket\n")
    m = len(poly)
    # end caps: split the L into two convex quads -> triangles
    quads = [[0, 1, 2, 3], [0, 3, 4, 5]]
    for q in quads:
        for i, j in ((1, 2), (2, 3)):
            # x = 0 cap faces -x, x = L cap faces +x
            tri(f, P(0, poly[q[0]]), P(0, poly[q[j]]), P(0, poly[q[i]]))
            tri(f, P(L, poly[q[0]]), P(L, poly[q[i]]), P(L, poly[q[j]]))
    # side walls
    for k in range(m):
        a, b = poly[k], poly[(k + 1) % m]
        tri(f, P(0, a), P(0, b), P(L, b))
        tri(f, P(0, a), P(L, b), P(L, a))
    f.write("endsolid bracket\n")
print("wrote test_bracket_mm.stl")
