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


def steel(**overrides):
    """A plain steel material for tests; override any field."""
    kwargs = {"name": "Steel", "E": 200000, "nu": 0.3, "yield_strength": 250}
    kwargs.update(overrides)
    return Material(**kwargs)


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
        steel(density=-1)


# --- yield strength ----------------------------------------------------------------

def test_yield_strength_is_stored():
    assert steel().yield_strength == 250


def test_yield_strength_accepts_text():
    assert steel(yield_strength=" 300 ").yield_strength == 300


@pytest.mark.parametrize("missing", [None, ""])
def test_yield_strength_is_required(missing):
    with pytest.raises(MaterialError, match="Enter a yield strength"):
        steel(yield_strength=missing)


@pytest.mark.parametrize("bad", [0, -250])
def test_yield_strength_must_be_positive(bad):
    with pytest.raises(MaterialError, match="Yield strength must be greater than 0"):
        steel(yield_strength=bad)


def test_yield_strength_must_be_a_number():
    with pytest.raises(MaterialError, match="must be a number"):
        steel(yield_strength="strong")


# --- Material class --------------------------------------------------------------

def test_material_fills_in_G():
    m = Material("My alloy", E=150000, nu=0.31, yield_strength=300)
    assert m.G == pytest.approx(150000 / 2.62)
    assert m.density is None


def test_material_is_read_only():
    m = steel()
    with pytest.raises(Exception):
        m.E = 1


def test_blank_name_gets_default():
    assert steel(name="  ").name == "Custom material"


def test_to_dict_includes_yield_strength():
    assert steel().to_dict()["yield_strength"] == 250


# --- presets ---------------------------------------------------------------------

def test_presets_load_and_are_valid():
    presets = load_presets()
    assert len(presets) == 4
    for m in presets.values():
        assert m.E > 0 and m.G > 0 and -1 < m.nu < 0.5
        assert m.G == pytest.approx(m.E / (2 * (1 + m.nu)))
        assert m.yield_strength > 0
        assert m.density > 0


# key: (display name, E MPa, nu, minimum yield MPa)
EXPECTED_PRESETS = {
    "ss316l": ("Stainless steel 316L", 193000, 0.30, 170),
    "in718": ("Inconel 718", 200000, 0.29, 1034),
    "ti6al4v": ("Titanium Ti-6Al-4V", 113800, 0.342, 828),
    "al6061": ("Aluminum 6061-T6", 68900, 0.33, 241),
}


@pytest.mark.parametrize("key", EXPECTED_PRESETS)
def test_preset_values(key):
    name, E, nu, yield_strength = EXPECTED_PRESETS[key]
    m = load_presets()[key]
    assert (m.name, m.E, m.nu, m.yield_strength) == (name, E, nu, yield_strength)


def test_preset_names_for_dropdown():
    assert preset_names() == [v[0] for v in EXPECTED_PRESETS.values()]


@pytest.mark.parametrize("name", ["in718", "IN718", "Inconel 718", " inconel 718 "])
def test_preset_lookup_by_key_or_name(name):
    m = Material.preset(name)
    assert m.E == 200000 and m.nu == 0.29


def test_unknown_preset_lists_options():
    with pytest.raises(MaterialError, match="Available: Stainless steel 316L"):
        Material.preset("unobtainium")


# --- D matrix (stress = D @ strain) ------------------------------------------------

def test_D_is_symmetric_and_positive_definite():
    D = steel().D
    assert D.shape == (6, 6)
    assert np.allclose(D, D.T)
    assert np.all(np.linalg.eigvalsh(D) > 0)


def test_D_uniaxial_stress_gives_E_and_nu():
    # Pull in x only: the strain is D^-1 @ [1, 0, 0, 0, 0, 0]
    m = steel()
    strain = np.linalg.solve(m.D, [1, 0, 0, 0, 0, 0])
    assert 1 / strain[0] == pytest.approx(m.E)              # sigma_xx / eps_xx = E
    assert -strain[1] / strain[0] == pytest.approx(m.nu)    # sideways shrink = nu
    assert -strain[2] / strain[0] == pytest.approx(m.nu)


def test_D_shear_uses_engineering_strain():
    # tau = G * gamma, with gamma the engineering shear strain
    m = steel()
    stress = m.D @ np.array([0, 0, 0, 0, 0, 1e-3])
    assert stress[5] == pytest.approx(m.G * 1e-3)
    assert np.allclose(stress[:5], 0)


def test_D_matches_lame_form_used_in_the_demos():
    # The demo scripts build D from the Lame constants; both forms must agree.
    m = steel()
    lam = m.E * m.nu / ((1 + m.nu) * (1 - 2 * m.nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * m.G
    D[range(3, 6), range(3, 6)] = m.G
    assert np.allclose(m.D, D)


def test_bad_preset_file_names_the_entry(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"oops": {"name": "Oops", "E": 200000, "nu": 0.7, "yield_strength": 250}}')
    with pytest.raises(MaterialError, match="Preset 'oops'"):
        load_presets(bad)


def test_preset_missing_yield_strength_is_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"oops": {"name": "Oops", "E": 200000, "nu": 0.3}}')
    with pytest.raises(MaterialError, match="Preset 'oops'.*yield strength"):
        load_presets(bad)
