"""Read an Abaqus .inp mesh (as written by stl_to_inp.py) into a TetMesh.

    from fe_tool.mesher.inp import read_inp
    mesh = read_inp("part.inp")

Reads *NODE, *ELEMENT (TYPE=C3D10 only), *NSET, *ELSET (also with GENERATE)
and *SURFACE, TYPE=ELEMENT (rows of "elset, S#" or the name of another
surface). Other keywords, such as materials or steps, are skipped. Node and
element numbers in the file may be any positive integers; they are turned
into 0-based indices in file order.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from fe_tool.mesh import TetMesh

FACE_NUMBER = {"S1": 0, "S2": 1, "S3": 2, "S4": 3}


class InpError(ValueError):
    """The .inp file cannot be read. The message says where and why."""


def _options(keyword_line: str) -> dict:
    """'*NSET, NSET=Fixed, GENERATE' -> {'NSET': 'FIXED', 'GENERATE': ''}  (upper case)."""
    opts = {}
    for part in keyword_line.split(",")[1:]:
        k, _, v = part.partition("=")
        opts[k.strip().upper()] = v.strip().upper()
    return opts


def _ints(values, path, line_no):
    try:
        return [int(v) for v in values]
    except ValueError:
        raise InpError(f"{Path(path).name}, line {line_no}: expected whole numbers, got '{', '.join(values)}'") from None


def read_inp(path) -> TetMesh:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mesh file not found: {path}")

    node_ids, coords = [], []
    elem_ids, conn = [], []
    nsets, elsets, surfaces = {}, {}, {}
    units = ""
    mode, name, generate = None, None, False

    with open(path, encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("**"):
                m = re.search(r"length unit:\s*(\w+)", line)
                if m:
                    units = m.group(1)
                continue
            if line.startswith("*"):
                kw = line.split(",")[0].strip().upper()
                opts = _options(line)
                mode, name, generate = None, None, "GENERATE" in opts
                if kw == "*NODE":
                    mode = "node"
                    if "NSET" in opts:
                        name = opts["NSET"]; nsets.setdefault(name, [])
                elif kw == "*ELEMENT":
                    etype = opts.get("TYPE", "")
                    if etype != "C3D10":
                        raise InpError(f"{path.name}, line {line_no}: element type '{etype or '?'}' is not "
                                       "supported. This tool uses 10-node tetrahedra (C3D10).")
                    mode = "elem"
                    if "ELSET" in opts:
                        name = opts["ELSET"]; elsets.setdefault(name, [])
                elif kw == "*NSET":
                    mode, name = "nset", opts.get("NSET")
                    nsets.setdefault(name, [])
                elif kw == "*ELSET":
                    mode, name = "elset", opts.get("ELSET")
                    elsets.setdefault(name, [])
                elif kw == "*SURFACE":
                    if opts.get("TYPE", "ELEMENT") != "ELEMENT":
                        raise InpError(f"{path.name}, line {line_no}: only element-based surfaces are supported")
                    mode, name = "surf", opts.get("NAME")
                    surfaces.setdefault(name, [])
                continue

            values = [v.strip() for v in line.split(",") if v.strip()]
            if mode == "node":
                if len(values) < 4:
                    raise InpError(f"{path.name}, line {line_no}: a node needs an id and x, y, z")
                node_ids.append(_ints(values[:1], path, line_no)[0])
                coords.append([float(v) for v in values[1:4]])
                if name:
                    nsets[name].append(node_ids[-1])
            elif mode == "elem":
                ids = _ints(values, path, line_no)
                if len(ids) != 11:
                    raise InpError(f"{path.name}, line {line_no}: a C3D10 element needs an id and 10 nodes, "
                                   f"got {len(ids) - 1} nodes")
                elem_ids.append(ids[0]); conn.append(ids[1:])
                if name:
                    elsets[name].append(ids[0])
            elif mode in ("nset", "elset"):
                ids = _ints(values, path, line_no)
                if generate:
                    start, stop, step = (ids + [1])[:3]
                    ids = list(range(start, stop + 1, step))
                (nsets if mode == "nset" else elsets)[name] += ids
            elif mode == "surf":
                surfaces[name].append([v.upper() for v in values])

    if not node_ids:
        raise InpError(f"{path.name}: no *NODE section found")
    if not elem_ids:
        raise InpError(f"{path.name}: no C3D10 elements found")

    # file ids (any positive integers) -> 0-based indices
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    elem_index = {eid: i for i, eid in enumerate(elem_ids)}
    if len(node_index) != len(node_ids):
        raise InpError(f"{path.name}: the same node id is used twice")

    def to_index(ids, table, what, set_name):
        try:
            return [table[i] for i in ids]
        except KeyError as e:
            raise InpError(f"{path.name}: {set_name} refers to {what} {e.args[0]}, which does not exist") from None

    elements = np.array([to_index(c, node_index, "node", f"element {eid}") for eid, c in zip(elem_ids, conn)])
    node_sets = {k: to_index(v, node_index, "node", f"*NSET {k}") for k, v in nsets.items()}
    elem_sets = {k: to_index(v, elem_index, "element", f"*ELSET {k}") for k, v in elsets.items()}

    def expand(surface, seen=()):
        if surface in seen:
            raise InpError(f"{path.name}: *SURFACE {surface} refers to itself")
        faces = []
        for row in surfaces[surface]:
            if len(row) >= 2:                                   # "elset, S3"  (or "element id, S3")
                target, face = row[0], row[1]
                if face not in FACE_NUMBER:
                    raise InpError(f"{path.name}: *SURFACE {surface}: unknown face '{face}' (use S1..S4)")
                if target in elem_sets:
                    elems = elem_sets[target]
                elif target.isdigit():
                    elems = to_index([int(target)], elem_index, "element", f"*SURFACE {surface}")
                else:
                    raise InpError(f"{path.name}: *SURFACE {surface} uses element set '{target}', which does not exist")
                faces += [(e, FACE_NUMBER[face]) for e in elems]
            else:                                               # the name of another surface
                if row[0] not in surfaces:
                    raise InpError(f"{path.name}: *SURFACE {surface} includes '{row[0]}', which does not exist")
                faces += expand(row[0], seen + (surface,))
        return faces

    # Names in the file are case-insensitive; keep the upper-case form (SURF_3, EXTERIOR, ...).
    return TetMesh(nodes=np.array(coords), elements=elements,
                   surfaces={k: expand(k) for k in surfaces},
                   node_sets=node_sets, units=units)
