"""Independent sanity check of an .inp written by stl_to_inp.py.
Usage: python check_inp.py part.inp"""
import sys
from collections import Counter
import numpy as np

EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
FACES = {"S1": (0, 1, 2), "S2": (0, 3, 1), "S3": (1, 3, 2), "S4": (2, 3, 0)}


def parse(path):
    nodes, elems, elsets, surfs = {}, {}, {}, {}
    mode, name = None, None
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            kw = line.upper()
            mode, name = None, None
            if kw.startswith("*NODE"):
                mode = "node"
            elif kw.startswith("*ELEMENT"):
                mode = "elem"
            elif kw.startswith("*ELSET"):
                mode, name = "elset", kw.split("ELSET=")[1].split(",")[0]
                elsets[name] = []
            elif kw.startswith("*SURFACE"):
                mode, name = "surf", kw.split("NAME=")[1].split(",")[0]
                surfs[name] = []
            continue
        v = [s.strip() for s in line.split(",") if s.strip()]
        if mode == "node":
            nodes[int(v[0])] = [float(x) for x in v[1:4]]
        elif mode == "elem":
            elems[int(v[0])] = [int(x) for x in v[1:]]
        elif mode == "elset":
            elsets[name] += [int(x) for x in v]
        elif mode == "surf":
            surfs[name].append(v)
    return nodes, elems, elsets, surfs


def expand(surfs, elsets, name):
    out = []
    for row in surfs[name]:
        if len(row) == 2:
            out += [(e, row[1]) for e in elsets[row[0].upper()]]
        else:
            out += expand(surfs, elsets, row[0].upper())
    return out


nodes, elems, elsets, surfs = parse(sys.argv[1])
N = len(nodes)
assert sorted(nodes) == list(range(1, N + 1)), "node ids not 1..N"
X = np.array([nodes[i] for i in range(1, N + 1)])
E = np.array([elems[i] for i in range(1, len(elems) + 1)])
assert E.shape[1] == 10

# 1. mid-side nodes sit at the midpoint of the Abaqus edge they belong to
size = np.linalg.norm(X.max(0) - X.min(0))
err = max(np.abs(X[E[:, 4 + k] - 1] - 0.5 * (X[E[:, a] - 1] + X[E[:, b] - 1])).max()
          for k, (a, b) in enumerate(EDGES))
print(f"max mid-node offset from edge midpoint: {err:.2e} (model size {size:.3g})")
assert err < 1e-8 * size

# 2. positive volumes
c = X[E[:, :4] - 1]
vol = np.einsum("ij,ij->i", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0]) / 6
print(f"elements {len(E)}, min vol {vol.min():.3g}, total vol {vol.sum():.6g}")
assert (vol > 0).all()

# 3. boundary faces (appear in exactly one element) == union of SURF_k, no overlaps
count = Counter()
key_of = {}
for e, conn in enumerate(E, start=1):
    for f, idx in FACES.items():
        k = tuple(sorted(conn[list(idx)]))
        count[k] += 1
        key_of[(e, f)] = k
boundary = {k for k, n in count.items() if n == 1}
in_surfs = Counter()
for name in surfs:
    if name != "EXTERIOR":
        for ef in expand(surfs, elsets, name):
            in_surfs[key_of[(ef[0], ef[1])]] += 1
assert set(in_surfs) == boundary, "surfaces don't cover exactly the boundary"
assert max(in_surfs.values()) == 1, "a face is in two surfaces"
assert len(expand(surfs, elsets, "EXTERIOR")) == len(boundary)
print(f"{len(boundary)} boundary faces, all in exactly one of "
      f"{len(surfs) - 1} surfaces")
print("OK")
