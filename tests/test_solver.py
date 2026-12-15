"""Tests for the Tet10 static solver."""
from pathlib import Path

import numpy as np
import pytest

from fe_tool.bc import BoundaryConditions, select_plane, select_nodes
from fe_tool.materials import Material
from fe_tool.mesh import TetMesh
from fe_tool.sample_meshes import make_box_mesh, beam
from fe_tool.solver import (BlockTridiagonal, SolverError, element_stiffness, level_blocks, solve,
                            von_mises, shape_gradients, GAUSS_POINTS, GAUSS_WEIGHT)

STEEL = Material("steel", E=200000.0, nu=0.3, yield_strength=250.0)
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _tension_bar(div=(4, 2, 2)):
    m = make_box_mesh((40.0, 10.0, 10.0), div)
    b = BoundaryConditions(m)
    # minimal supports: x fixed on x=0, plus enough y/z to stop rigid motion without restraining Poisson
    b.fix(select_plane(m, "x", 0.0), dirs="x")
    origin = np.flatnonzero(np.all(np.isclose(m.nodes, [0, 0, 0]), axis=1))
    b.fix(select_nodes(m, origin), dirs="yz")
    y_end = np.flatnonzero(np.all(np.isclose(m.nodes, [0, 10, 0]), axis=1))
    b.fix(select_nodes(m, y_end), dirs="z")
    z_end = np.flatnonzero(np.all(np.isclose(m.nodes, [0, 0, 10]), axis=1))
    b.fix(select_nodes(m, z_end), dirs="y")
    b.face_force(select_plane(m, "x", 40.0), (1000.0, 0, 0))       # 10 MPa on 100 mm^2
    return m, b


# --- building blocks -------------------------------------------------------------------------
def test_shape_function_gradients_sum_to_zero():
    for p in [(0.1, 0.2, 0.3), (0, 0, 0), (0.25, 0.25, 0.25)]:
        assert np.allclose(shape_gradients(*p).sum(axis=0), 0.0)


def test_gauss_weights_give_reference_volume():
    assert np.isclose(len(GAUSS_POINTS) * GAUSS_WEIGHT, 1.0 / 6.0)


def test_element_stiffness_symmetric_with_six_rigid_modes():
    m = make_box_mesh((10.0, 10.0, 10.0), (1, 1, 1))
    Ke = element_stiffness(m, STEEL.D)
    assert np.allclose(Ke, Ke.transpose(0, 2, 1), atol=1e-6 * np.abs(Ke).max())
    ev = np.linalg.eigvalsh(Ke[0])
    assert (np.abs(ev) < 1e-8 * ev.max()).sum() == 6           # 3 translations + 3 rotations
    assert (ev > 1e-8 * ev.max()).sum() == 24


def test_level_blocks_cover_every_node_once():
    m = beam(60.0, 10.0, 10.0, cell=5.0)
    order, starts = level_blocks(m, min_block_dofs=30)
    assert sorted(order.tolist()) == list(range(m.n_nodes))
    assert starts[0] == 0 and starts[-1] == m.n_nodes and np.all(np.diff(starts) > 0)


def test_block_tridiagonal_matches_dense():
    # deterministic "random" numbers (numpy.random is blocked by Smart App Control on some PCs)
    def pseudo(shape, seed):
        return np.sin(seed + 12.9898 * np.arange(np.prod(shape))).reshape(shape)
    sizes = [5, 7, 4, 6]
    n = sum(sizes)
    A = np.zeros((n, n))
    s = np.concatenate([[0], np.cumsum(sizes)])
    for k in range(len(sizes)):
        for j in (k, k + 1):
            if j < len(sizes):
                A[s[k]:s[k + 1], s[j]:s[j + 1]] = pseudo((sizes[k], sizes[j]), 10 * k + j)
    A = np.triu(A)
    A = A + A.T + 4 * n * np.eye(n)                            # SPD, block tridiagonal
    b = pseudo((n,), 99)
    diag = [A[s[k]:s[k + 1], s[k]:s[k + 1]].copy() for k in range(len(sizes))]
    upper = [A[s[k]:s[k + 1], s[k + 1]:s[k + 2]].copy() for k in range(len(sizes) - 1)]
    x = np.concatenate(BlockTridiagonal(diag, upper).solve([b[s[k]:s[k + 1]] for k in range(len(sizes))]))
    assert np.allclose(x, np.linalg.solve(A, b))


def test_von_mises_known_states():
    assert np.isclose(von_mises(np.array([100.0, 0, 0, 0, 0, 0])), 100.0)           # uniaxial
    assert np.isclose(von_mises(np.array([0, 0, 0, 0, 0, 50.0])), 50.0 * np.sqrt(3))  # pure shear
    assert np.isclose(von_mises(np.array([70.0, 70.0, 70.0, 0, 0, 0])), 0.0)         # hydrostatic


# --- whole solves ----------------------------------------------------------------------------
def test_uniform_tension_patch_test_is_exact():
    m, b = _tension_bar()
    r = solve(m, STEEL, b)
    tip = np.isclose(m.nodes[:, 0], 40.0)
    assert np.allclose(r.displacement[tip, 0], 10.0 * 40.0 / STEEL.E, rtol=1e-8)     # sigma L / E
    assert np.allclose(r.stress[:, 0], 10.0, atol=1e-8)
    assert np.allclose(r.stress[:, 1:], 0.0, atol=1e-8)
    assert np.allclose(r.von_mises, 10.0, atol=1e-8)
    # lateral contraction -nu * strain * width
    top = np.isclose(m.nodes[:, 1], 10.0)
    assert np.allclose(r.displacement[top, 1], -STEEL.nu * 10.0 / STEEL.E * 10.0, rtol=1e-8)
    assert np.isclose(r.safety_factor, 25.0)


def test_equilibrium_reactions_balance_applied_load():
    m = beam(60.0, 10.0, 10.0, cell=5.0)
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    b.face_force(select_plane(m, "x", 60.0), (0.0, 50.0, -200.0))
    r = solve(m, STEEL, b)
    assert np.allclose(r.reactions.sum(axis=0) + r.applied.sum(axis=0), 0.0, atol=1e-6)
    assert np.allclose(r.applied.sum(axis=0), [0.0, 50.0, -200.0])


def test_cantilever_matches_beam_theory():
    L, h, P = 100.0, 10.0, 100.0
    m = beam(L, h, h, cell=5.0)
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    b.face_force(select_plane(m, "x", L), (0.0, 0.0, -P))
    r = solve(m, STEEL, b)
    I = h ** 4 / 12
    G = STEEL.E / (2 * (1 + STEEL.nu))
    theory = P * L ** 3 / (3 * STEEL.E * I) + P * L / (5 / 6 * G * h * h)   # bending + shear
    tip = np.isclose(m.nodes[:, 0], L)
    assert r.displacement[tip, 2].mean() == pytest.approx(-theory, rel=0.03)
    # bending stress at mid-span, top fibre: M c / I
    mid_top = np.isclose(m.nodes[:, 0], L / 2) & np.isclose(m.nodes[:, 2], h)
    assert r.stress[mid_top, 0].mean() == pytest.approx(P * L / 2 * (h / 2) / I, rel=0.05)


def test_prescribed_displacement():
    m = make_box_mesh((40.0, 10.0, 10.0), (4, 2, 2))
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    b.constrain(select_plane(m, "x", 40.0), x=0.02, y=0.0, z=0.0)
    r = solve(m, STEEL, b)
    tip = np.isclose(m.nodes[:, 0], 40.0)
    assert np.allclose(r.displacement[tip, 0], 0.02)
    assert r.reactions[tip, 0].sum() > 0                          # pulling needs a positive force
    assert np.allclose(r.reactions.sum(axis=0), 0.0, atol=1e-6)   # no applied loads


def test_unsupported_part_is_refused():
    m = make_box_mesh((40.0, 10.0, 10.0), (4, 2, 2))
    b = BoundaryConditions(m)
    b.face_force(select_plane(m, "x", 40.0), (1000.0, 0, 0))
    with pytest.raises(SolverError, match="no supports"):
        solve(m, STEEL, b)


def test_part_that_can_spin_is_refused():
    m = make_box_mesh((40.0, 10.0, 10.0), (4, 2, 2))
    b = BoundaryConditions(m)
    axis = np.flatnonzero(np.isclose(m.nodes[:, 1], 0.0) & np.isclose(m.nodes[:, 2], 0.0))
    b.fix(select_nodes(m, axis))                                  # a line of nodes: it can spin about x
    b.face_force(select_plane(m, "x", 40.0), (1000.0, 0, 0))
    with pytest.raises(SolverError, match="singular"):
        solve(m, STEEL, b)


def test_part_that_can_slide_is_refused():
    # only x fixed on one face: the part can still slide in y and z and spin about x. Here Cholesky
    # does not fail (the zero pivots come out as tiny positive numbers), so the pivot check must catch it.
    m = make_box_mesh((40.0, 10.0, 10.0), (4, 2, 2))
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0), dirs="x")
    b.face_force(select_plane(m, "x", 40.0), (1000.0, 0, 0))
    with pytest.raises(SolverError, match="singular"):
        solve(m, STEEL, b)


def test_mesh_in_other_units_is_refused():
    m = make_box_mesh((4.0, 1.0, 1.0), (4, 2, 2))
    m = TetMesh(m.nodes, m.elements, m.surfaces, m.node_sets, units="cm")
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    with pytest.raises(SolverError, match="mm"):
        solve(m, STEEL, b)


def test_wrong_size_force_vector_is_refused():
    m = make_box_mesh((40.0, 10.0, 10.0), (4, 2, 2))
    with pytest.raises(SolverError, match="different mesh"):
        solve(m, STEEL, (np.array([0, 1, 2]), np.zeros(3), np.zeros(5)))


def test_summary_and_save(tmp_path):
    m, b = _tension_bar()
    r = solve(m, STEEL, b)
    text = r.summary()
    assert "Max von Mises stress: 10 MPa" in text and "Safety factor against yield: 25" in text
    r.save(tmp_path / "out.npz")
    data = np.load(tmp_path / "out.npz")
    assert np.allclose(data["von_mises"], r.von_mises)


# --- the two assignment beams (slow: about 10 s each) -------------------------------------------
@pytest.mark.parametrize("name, tip_mm", [("Simple_Beam", 5.87), ("Modified_Beam", 7.93)])
def test_assignment_beams(name, tip_mm):
    if not __import__("os").environ.get("FE_SLOW_TESTS"):
        pytest.skip("set FE_SLOW_TESTS=1 to mesh and solve the assignment beams")
    from fe_tool.mesher import run, read_inp
    out = EXAMPLES / "meshes" / f"{name}.inp"
    if not out.exists():
        run(str(EXAMPLES / "stl" / f"{name}.STL"), 100.0, "mm", "mm", str(out), log=lambda *a: None)
    m = read_inp(out)
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    b.face_force(select_plane(m, "x", m.nodes[:, 0].max()), (0.0, 0.0, -1000.0))
    r = solve(m, STEEL, b)
    tip = np.isclose(m.nodes[:, 0], m.nodes[:, 0].max())
    assert -r.displacement[tip, 2].mean() == pytest.approx(tip_mm, rel=0.02)
    assert np.allclose(r.reactions.sum(axis=0), [0, 0, 1000.0], atol=1e-3)
