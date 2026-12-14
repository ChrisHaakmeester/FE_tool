"""Tests for the Tkinter material panel. The window is created hidden.

These tests use their own fixed preset list (tests/data/panel_test_presets.json),
so they test how the panel behaves and keep passing when the real material
list in fe_tool/materials.json changes.
"""

import tkinter as tk
from pathlib import Path

import pytest

import fe_tool.materials
from fe_tool.gui.material_panel import CUSTOM, CUSTOM_NAME, MaterialPanel
from fe_tool.materials import MaterialError

TEST_PRESETS = Path(__file__).parent / "data" / "panel_test_presets.json"


@pytest.fixture(autouse=True)
def fixed_presets(monkeypatch):
    monkeypatch.setattr(fe_tool.materials, "PRESETS_FILE", TEST_PRESETS)


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available for Tkinter")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def changes():
    return []  # every value passed to on_change, in order


@pytest.fixture
def panel(root, changes):
    return MaterialPanel(root, on_change=changes.append)


def box(panel, key):
    return panel.vars[key].get()


def type_into(panel, key, text):
    """Simulate the user replacing a box's contents."""
    panel.vars[key].set(text)


# --- presets ---------------------------------------------------------------------

def test_starts_with_structural_steel(panel):
    assert panel.choice.get() == "Structural steel"
    m = panel.get_material()
    assert m.name == "Structural steel" and m.E == 200000 and m.nu == 0.3
    assert box(panel, "E") == "200000"
    assert box(panel, "nu") == "0.3"
    assert box(panel, "G") == "76923.1"
    assert box(panel, "yield_strength") == "250"
    assert set(panel.vars) == {"E", "nu", "G", "yield_strength"}  # no density box


def test_dropdown_lists_presets_and_custom(panel):
    values = list(panel.combo.cget("values"))
    assert values[0] == "Structural steel"
    assert values[-1] == CUSTOM
    assert len(values) == 6  # 5 presets + Custom


def test_selecting_preset_fills_boxes(panel, changes):
    panel.select("Aluminum 6061-T6")
    assert box(panel, "E") == "68900"
    assert box(panel, "nu") == "0.33"
    assert box(panel, "yield_strength") == "276"
    assert panel.get_material().name == "Aluminum 6061-T6"
    assert changes[-1].name == "Aluminum 6061-T6"


def test_select_by_short_key(panel):
    panel.select("al6061")
    assert panel.choice.get() == "Aluminum 6061-T6"


def test_unknown_preset_raises(panel):
    with pytest.raises(MaterialError):
        panel.select("unobtainium")


def test_preset_marks_G_as_calculated(panel):
    assert panel._tags["G"].cget("text") == "calculated"
    assert panel._tags["E"].cget("text") == ""


# --- editing switches to Custom ------------------------------------------------------

def test_editing_switches_to_custom(panel):
    type_into(panel, "E", "210000")
    assert panel.choice.get() == CUSTOM
    m = panel.get_material()
    assert m.name == CUSTOM_NAME
    assert m.E == 210000 and m.nu == pytest.approx(0.3)
    assert box(panel, "G") == "80769.2"  # 210000 / 2.6


def test_editing_yield_strength_switches_to_custom(panel):
    type_into(panel, "yield_strength", "350")
    m = panel.get_material()
    assert panel.choice.get() == CUSTOM
    assert m.yield_strength == 350 and m.E == 200000


def test_typing_yield_strength_does_not_change_which_box_is_calculated(panel):
    type_into(panel, "yield_strength", "350")
    assert panel._tags["G"].cget("text") == "calculated"


# --- the two most recent boxes are the inputs --------------------------------------------

def test_typing_G_makes_E_calculated(panel):
    # inputs start as E and nu; typing G drops the oldest (E)
    type_into(panel, "G", "80000")
    assert panel._tags["E"].cget("text") == "calculated"
    assert box(panel, "E") == "208000"  # 2 * 80000 * 1.3
    assert panel.get_material().E == pytest.approx(208000)


def test_typing_E_then_G_makes_nu_calculated(panel):
    type_into(panel, "E", "200000")
    type_into(panel, "G", "80000")
    assert panel._tags["nu"].cget("text") == "calculated"
    assert box(panel, "nu") == "0.25"  # 200000 / (2 * 80000) - 1


# --- invalid input -------------------------------------------------------------------

def test_invalid_nu_shows_error_and_no_material(panel, changes):
    type_into(panel, "nu", "0.6")
    assert panel.get_material() is None
    assert changes[-1] is None
    assert "between -1 and 0.5" in panel.status.cget("text")
    assert box(panel, "G") == ""  # nothing to calculate from


def test_text_instead_of_number(panel):
    type_into(panel, "E", "abc")
    assert panel.get_material() is None
    assert "must be a number" in panel.status.cget("text")


def test_fixing_error_recovers(panel):
    type_into(panel, "nu", "0.6")
    type_into(panel, "nu", "0.25")
    assert panel.get_material() is not None
    assert "Ready" in panel.status.cget("text")


def test_blank_yield_strength_shows_error(panel):
    type_into(panel, "yield_strength", "")
    assert panel.get_material() is None
    assert "Enter a yield strength" in panel.status.cget("text")
    assert box(panel, "G") == "76923.1"  # E and nu are fine, so G is still shown


def test_negative_yield_strength_shows_error(panel):
    type_into(panel, "yield_strength", "-5")
    assert panel.get_material() is None
    assert "Yield strength must be greater than 0" in panel.status.cget("text")


# --- Custom keeps values ------------------------------------------------------------

def test_choosing_custom_keeps_current_values(panel):
    panel.select("Copper")
    panel.select(CUSTOM)
    m = panel.get_material()
    assert m.name == CUSTOM_NAME and m.E == 117000 and m.nu == 0.34
