"""BoundaryConditions: collects constraints and loads, then builds the arrays the solver needs.

    bcs = BoundaryConditions(mesh)
    bcs.fix(select_plane(mesh, "x", 0.0))                         # fixed support
    bcs.face_force(select_plane(mesh, "x", 10.0), (1000, 0, 0))   # 1000 N spread over a face
    fixed_dofs, fixed_values, f = bcs.build()
"""
from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

from fe_tool.mesh import TetMesh as Mesh
from .selection import Selection
from . import loads

DIRS = "xyz"


class BuiltBCs(NamedTuple):
    fixed_dofs: np.ndarray     # (K,) int,   global dof index = 3*node + direction
    fixed_values: np.ndarray   # (K,) float, imposed displacement (mm) for each fixed dof
    f: np.ndarray              # (3N,) float, nodal forces (N)


@dataclass
class BCItem:
    id: int
    kind: str                  # 'constraint' | 'point_force' | 'face_force' | 'traction' | 'pressure'
    selection: Selection
    values: dict               # kind-specific numbers, kept so a GUI can list / edit / redraw them
    label: str = ""


class BoundaryConditions:
    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        self._items: list[BCItem] = []
        self._next_id = 1

    # ---------- bookkeeping ----------
    @property
    def items(self) -> list:
        return list(self._items)

    def remove(self, item_id: int):
        n = len(self._items)
        self._items = [it for it in self._items if it.id != item_id]
        if len(self._items) == n:
            raise KeyError(f"no boundary condition with id {item_id}")

    def clear(self):
        self._items.clear()

    def _add(self, kind, selection, values, label):
        if len(selection) == 0:
            raise ValueError("selection is empty")
        if selection.node_ids.max() >= self.mesh.n_nodes:
            raise ValueError("selection refers to nodes that are not in this mesh")
        item = BCItem(self._next_id, kind, selection, values, label or f"{kind}: {selection.label}")
        self._next_id += 1
        self._items.append(item)
        return item

    def _vec3(self, v, name):
        v = np.asarray(v, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError(f"{name} must be 3 finite numbers (x, y, z)")
        return v

    # ---------- constraints ----------
    def constrain(self, selection: Selection, x=None, y=None, z=None, label=""):
        """Impose displacement (mm) on the selected nodes. A direction left as None stays free."""
        vals = {"x": x, "y": y, "z": z}
        if all(v is None for v in vals.values()):
            raise ValueError("constrain: give at least one of x, y, z")
        if any(v is not None and not np.isfinite(v) for v in vals.values()):
            raise ValueError("constrain: displacement values must be finite numbers")
        return self._add("constraint", selection, vals, label)

    def fix(self, selection: Selection, dirs: str = "xyz", label=""):
        """Fixed support (zero displacement). dirs='xyz' fixes everything; 'yz' leaves x free (roller)."""
        if not dirs or set(dirs) - set(DIRS):
            raise ValueError("dirs must be made of the letters x, y, z")
        return self.constrain(selection, **{d: 0.0 for d in dirs}, label=label)

    # ---------- loads ----------
    def point_force(self, selection: Selection, force, split=None, label=""):
        """Force vector (N) on node(s). With several nodes pass split=True (share the total
        between them) or split=False (apply the force on EACH node)."""
        force = self._vec3(force, "force")
        if len(selection) > 1 and split is None:
            raise ValueError(f"selection has {len(selection)} nodes: pass split=True to share the "
                             "total force between them, or split=False to apply it on each node")
        return self._add("point_force", selection, {"force": force, "split": bool(split)}, label)

    def _surface(self, selection: Selection):
        tris = selection.triangles(self.mesh)
        if len(tris) == 0:
            raise ValueError("the selection contains no surface faces (a surface load needs "
                             "selected nodes that form triangles on the outside of the part)")
        return tris

    def face_force(self, selection: Selection, force, label=""):
        """TOTAL force vector (N) spread over the selected surface, in proportion to area."""
        self._surface(selection)
        return self._add("face_force", selection, {"force": self._vec3(force, "force")}, label)

    def traction(self, selection: Selection, traction, label=""):
        """Distributed load as force PER AREA vector (N/mm^2 = MPa), same on every triangle."""
        self._surface(selection)
        return self._add("traction", selection, {"traction": self._vec3(traction, "traction")}, label)

    def pressure(self, selection: Selection, p: float, label=""):
        """Pressure (MPa) normal to the surface. Positive pushes INTO the part."""
        self._surface(selection)
        if not np.isfinite(p):
            raise ValueError("pressure must be a finite number")
        return self._add("pressure", selection, {"p": float(p)}, label)

    # ---------- build ----------
    def item_force(self, item: BCItem) -> np.ndarray:
        """Global nodal force vector (3N,) produced by one load item (zeros for constraints)."""
        m, n = self.mesh, self.mesh.n_nodes
        f = np.zeros(3 * n)
        if item.kind == "point_force":
            share = item.values["force"] / (len(item.selection) if item.values["split"] else 1)
            for node in item.selection.node_ids:
                f[3 * node:3 * node + 3] += share
        elif item.kind == "face_force":
            f = loads.total_force_to_nodal(n, m.nodes, item.selection.triangles(m), item.values["force"])
        elif item.kind == "traction":
            f = loads.traction_to_nodal(n, m.nodes, item.selection.triangles(m), item.values["traction"])
        elif item.kind == "pressure":
            f = loads.pressure_to_nodal(n, m.nodes, item.selection.triangles(m), item.values["p"])
        return f

    def build(self) -> BuiltBCs:
        fixed: dict[int, float] = {}
        f = np.zeros(3 * self.mesh.n_nodes)
        for item in self._items:
            if item.kind == "constraint":
                for node in item.selection.node_ids:
                    for d, name in enumerate(DIRS):
                        value = item.values[name]
                        if value is None:
                            continue
                        dof = 3 * int(node) + d
                        if dof in fixed and not np.isclose(fixed[dof], value):
                            raise ValueError(f"conflicting constraints on node {node} direction {name}: "
                                             f"{fixed[dof]:g} and {value:g} (see '{item.label}')")
                        fixed[dof] = float(value)
            else:
                f += self.item_force(item)
        dofs = np.array(sorted(fixed), dtype=int)
        return BuiltBCs(dofs, np.array([fixed[d] for d in dofs], dtype=float), f)

    # ---------- checks and report ----------
    def check(self) -> list:
        """Human-readable warnings. An empty list means nothing suspicious was found."""
        warnings = []
        dofs, values, f = self.build()
        if len(dofs) == 0:
            warnings.append("No constraints: the part can move freely, the solver will fail.")
        else:
            # rigid-body motions (3 translations + 3 rotations) must all be blocked by the constraints
            nodes = self.mesh.nodes
            r = nodes - nodes.mean(axis=0)
            modes = np.zeros((3 * self.mesh.n_nodes, 6))
            for d in range(3):
                modes[d::3, d] = 1.0
                axis = np.zeros(3); axis[d] = 1.0
                modes[:, 3 + d] = np.cross(axis, r).ravel()
            blocked = np.linalg.matrix_rank(modes[dofs], tol=1e-9 * np.abs(modes).max())
            if blocked < 6:
                warnings.append(f"Under-constrained: only {blocked} of 6 rigid-body motions are blocked, "
                                "the part can still move or spin freely.")
        if not np.any(f) and not np.any(values):
            warnings.append("No loads or imposed displacements: the result will be zero everywhere.")
        return warnings

    def summary(self) -> str:
        built = self.build()
        lines = [f"{len(self._items)} boundary conditions on a mesh of {self.mesh.n_nodes} nodes:"]
        for it in self._items:
            lines.append(f"  [{it.id}] {it.label} ({len(it.selection)} nodes)")
        total = built.f.reshape(-1, 3).sum(axis=0)
        lines.append(f"Fixed dofs: {len(built.fixed_dofs)}   Total applied force (N): "
                     f"({total[0]:.6g}, {total[1]:.6g}, {total[2]:.6g})")
        lines += [f"WARNING: {w}" for w in self.check()]
        return "\n".join(lines)
