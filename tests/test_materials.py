"""Tests for fe_tool.materials. Run from the project folder with: python -m pytest"""

import numpy as np
import pytest

from fe_tool.materials import (
    Material,
    MaterialError,
    complete_properties,
    load_presets,
    preset_names,
)

STEEL_G = 200000 / (2 * 1.3)  # 76923.08 MPa


# --- E, nu, G: any two give the third ---------------------------------------

def test_G_from_E_and_nu():
    assert complete_properties(E=200000, nu=0.3) == pytest.approx((200000, 0.3, STEEL_G))


def test_nu_from_E_and_G():
    assert complete_properties(E=200000, G=STEEL_G) == pytest.approx((200000, 0.3, STEEL_G))


def test_E_from_nu_and_G():
    assert complete_properties(nu=0.3, G=STEEL_G) == pytest.approx((200000, 0.3, STEEL_G))


def test_all_three_consistent_is_accepted():
    # G rounded to a whole number, as a person would type it
    E, nu, G = complete_properties(E=200000, nu=0.3, G=76923)
    assert G == 76923


def test_all_three_inconsistent_is_rejected():
    with pytest.raises(MaterialError, match="don't agree"):
        complete_properties(E=200000, nu=0.3, G=80000)


def test_text_input_from_gui_fields():
    # GUI fields give strings; blank means "not entered"
    assert complete_properties(E=" 200000 ", nu="0.3", G="") == pytest.approx(
        (200000, 0.3, STEEL_G)
    )


# --- invalid input -------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [{}, {"E": 200000}, {"nu": 0.3, "G": ""}])
def test_fewer_than_two_values(kwargs):
    with pytest.raises(MaterialError, match="at least two"):
        complete_properties(**kwargs)


@pytest.mark.parametrize("nu", [0.5, 0.6, -1.0, -1.5])
def test_nu_out_of_range(nu):
    with pytest.raises(MaterialError, match="between -1 and 0.5"):
        complete_properties(E=200000, nu=nu)


def test_nu_out_of_range_when_calculated():
    # E = 200000 and G = 50000 would mean nu = 1.0, which is impossible
    with pytest.raises(MaterialError, match="between -1 and 0.5"):
        complete_properties(E=200000, G=50000)


@pytest.mark.parametrize("E", [0, -200000])
def test_E_must_be_positive(E):
    with pytest.raises(MaterialError, match="greater than 0"):
        complete_properties(E=E, nu=0.3)


def test_G_must_be_positive():
    with pytest.raises(MaterialError, match="greater than 0"):
        complete_properties(nu=0.3, G=-1)


@pytest.mark.parametrize("bad", ["abc", "nan", "inf"])
def test_non_numbers_rejected(bad):
    with pytest.raises(MaterialError, match="number"):
        complete_properties(E=bad, nu=0.3)


def test_density_must_be_positive():
    with pytest.raises(MaterialError, match="Density"):
        Material("Bad", E=200000, nu=0.3, density=-1)


# --- Material class --------------------------------------------------------------

def test_material_fills_in_G():
    m = Material("My alloy", E=150000, nu=0.31)
    assert m.G == pytest.approx(150000 / 2.62)
    assert m.density is None


def test_material_is_read_only():
    m = Material("Steel", E=200000, nu=0.3)
    with pytest.raises(Exception):
        m.E = 1


def test_blank_name_gets_default():
    assert Material("  ", E=200000, nu=0.3).name == "Custom material"


# --- D matrix --------------------------------------------------------------------

def test_D_shape_and_symmetry():
    D = Material("Steel", E=200000, nu=0.3).D
    assert D.shape == (6, 6)
    assert np.allclose(D, D.T)


def test_D_shear_terms_equal_G():
    m = Material("Steel", E=200000, nu=0.3)
    assert np.allclose(np.diag(m.D)[3:], m.G)


def test_D_uniaxial_stress_recovers_E_and_nu():
    # Pull in x only: strain_x = s/E, strain_y = strain_z = -nu * s/E, no shear
    m = Material("Steel", E=200000, nu=0.3)
    stress = np.array([100.0, 0, 0, 0, 0, 0])
    strain = np.linalg.solve(m.D, stress)
    assert strain[0] == pytest.approx(100 / 200000)
    assert strain[1] == pytest.approx(-0.3 * 100 / 200000)
    assert strain[2] == pytest.approx(-0.3 * 100 / 200000)
    assert np.allclose(strain[3:], 0)


def test_D_pure_shear():
    # Shear stress tau_xy = G * gamma_xy
    m = Material("Steel", E=200000, nu=0.3)
    strain = np.array([0, 0, 0, 0, 0, 0.001])
    assert (m.D @ strain)[5] == pytest.approx(m.G * 0.001)


def test_D_is_positive_definite():
    # A real material must store energy when deformed in any way
    D = Material("Concrete", E=30000, nu=0.2).D
    assert np.all(np.linalg.eigvalsh(D) > 0)


# --- presets ---------------------------------------------------------------------

def test_presets_load_and_are_valid():
    presets = load_presets()
    assert len(presets) == 6
    for m in presets.values():
        assert m.E > 0 and m.G > 0 and -1 < m.nu < 0.5
        assert m.G == pytest.approx(m.E / (2 * (1 + m.nu)))


def test_preset_names_for_dropdown():
    names = preset_names()
    assert names[0] == "Structural steel"
    assert "Aluminum 6061-T6" in names


@pytest.mark.parametrize("name", ["steel", "STEEL", "Structural steel", " structural steel "])
def test_preset_lookup_by_key_or_name(name):
    m = Material.preset(name)
    assert m.E == 200000 and m.nu == 0.3


def test_unknown_preset_lists_options():
    with pytest.raises(MaterialError, match="Available: Structural steel"):
        Material.preset("unobtainium")


def test_bad_preset_file_names_the_entry(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"oops": {"name": "Oops", "E": 200000, "nu": 0.7}}')
    with pytest.raises(MaterialError, match="Preset 'oops'"):
        load_presets(bad)
