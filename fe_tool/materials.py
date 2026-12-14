"""Isotropic linear elastic materials for the 3D FE solver.

Units: the solver uses the N-mm-MPa system, so E, G and yield strength are
in MPa and density (optional) is in tonne/mm^3.

Only two of E, nu, G are independent: G = E / (2 * (1 + nu)).

Material.D is the 6x6 matrix the solver uses: stress = D @ strain, with
strains ordered [xx, yy, zz, yz, xz, xy] and engineering shear strains.

This module has no GUI code. The GUI should use:
    preset_names()            -> list for a dropdown
    Material.preset(name)     -> a ready material
    complete_properties(...)  -> fill in the third value as the user types
    MaterialError             -> catch it and show str(error) to the user
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRESETS_FILE = Path(__file__).with_name("materials.json")

# If the user gives all three of E, nu, G, they must agree to within this
# relative tolerance (0.1 %), which allows for rounded hand-typed values.
CONSISTENCY_TOL = 1e-3


class MaterialError(ValueError):
    """Invalid material input. The message is written to be shown to users."""


def _to_float(value, label: str) -> float | None:
    """Convert GUI text or numbers to float. Empty input counts as 'not given'."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MaterialError(f"{label} must be a number (got '{value}').") from None
    if not math.isfinite(number):
        raise MaterialError(f"{label} must be a finite number (got '{value}').")
    return number


def _positive(value, label: str, required: bool) -> float | None:
    """A property that must be > 0. Blank/None is an error only if required."""
    number = _to_float(value, label)
    if number is None:
        if required:
            raise MaterialError(f"Enter a {label.lower()} (MPa).")
        return None
    if number <= 0:
        raise MaterialError(f"{label} must be greater than 0 (got {number:g}).")
    return number


def _check_nu(nu: float) -> None:
    if not -1.0 < nu < 0.5:
        raise MaterialError(
            f"Poisson's ratio ν must be between -1 and 0.5 (got {nu:.4g}). "
            "ν = 0.5 (perfectly incompressible) cannot be used in this solver."
        )


def complete_properties(E=None, nu=None, G=None) -> tuple[float, float, float]:
    """Return (E, nu, G) given at least two of them, after checking they are valid.

    Accepts numbers or text (as typed in a GUI field). Raises MaterialError
    with a user-readable message if the input is incomplete or invalid.
    """
    E = _to_float(E, "Young's modulus E")
    nu = _to_float(nu, "Poisson's ratio ν")
    G = _to_float(G, "Shear modulus G")

    given = sum(v is not None for v in (E, nu, G))
    if given < 2:
        raise MaterialError("Enter at least two of E, ν and G.")

    if E is not None and E <= 0:
        raise MaterialError(f"Young's modulus E must be greater than 0 (got {E:g}).")
    if G is not None and G <= 0:
        raise MaterialError(f"Shear modulus G must be greater than 0 (got {G:g}).")
    if nu is not None:
        _check_nu(nu)

    if given == 3:
        expected_G = E / (2 * (1 + nu))
        if abs(G - expected_G) > CONSISTENCY_TOL * expected_G:
            raise MaterialError(
                f"E, ν and G don't agree: with E = {E:g} and ν = {nu:g}, "
                f"G should be {expected_G:.6g}, not {G:g}. "
                "Enter only two of them and let the third be calculated."
            )
    elif nu is None:
        nu = E / (2 * G) - 1
        _check_nu(nu)  # e.g. E = 200000, G = 50000 would give nu = 1.0
    elif G is None:
        G = E / (2 * (1 + nu))
    else:  # E is None
        E = 2 * G * (1 + nu)

    return E, nu, G


@dataclass(frozen=True)
class Material:
    """An isotropic linear elastic material.

    Give any two of E, nu, G (the third is calculated) and the yield strength:
        Material("My alloy", E=150000, nu=0.31, yield_strength=300)
    """

    name: str
    E: float | None = None
    nu: float | None = None
    G: float | None = None
    yield_strength: float | None = None   # required; MPa
    density: float | None = None          # optional

    def __post_init__(self):
        E, nu, G = complete_properties(self.E, self.nu, self.G)
        yield_strength = _positive(self.yield_strength, "Yield strength", required=True)
        density = _positive(self.density, "Density", required=False)
        name = str(self.name).strip() or "Custom material"
        # The dataclass is frozen (read-only), so set the completed values directly.
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "E", E)
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "G", G)
        object.__setattr__(self, "yield_strength", yield_strength)
        object.__setattr__(self, "density", density)

    @property
    def D(self) -> np.ndarray:
        """6x6 constitutive matrix: stress = D @ strain.

        Voigt order [xx, yy, zz, yz, xz, xy] with ENGINEERING shear strains
        (gamma = 2 * epsilon), so the shear terms on the diagonal are just G.
        """
        E, nu = self.E, self.nu
        c = E / ((1 + nu) * (1 - 2 * nu))
        D = np.zeros((6, 6))
        D[:3, :3] = c * nu                       # coupling between normal directions
        D[[0, 1, 2], [0, 1, 2]] = c * (1 - nu)   # normal stiffness
        D[[3, 4, 5], [3, 4, 5]] = self.G         # shear stiffness
        return D

    @classmethod
    def preset(cls, name: str) -> "Material":
        """Look up a preset by its key ('steel') or display name ('Structural steel')."""
        presets = load_presets()
        wanted = str(name).strip().lower()
        for key, material in presets.items():
            if wanted in (key.lower(), material.name.lower()):
                return material
        available = ", ".join(m.name for m in presets.values())
        raise MaterialError(f"Unknown material '{name}'. Available: {available}.")

    def to_dict(self) -> dict:
        """Plain values, e.g. for filling GUI fields or saving a model."""
        return {"name": self.name, "E": self.E, "nu": self.nu, "G": self.G,
                "yield_strength": self.yield_strength, "density": self.density}


def load_presets(path: Path | str | None = None) -> dict[str, Material]:
    """Read the preset file (default: materials.json) and return {key: Material}, in file order."""
    path = PRESETS_FILE if path is None else path   # looked up at call time, so tests can swap it
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    presets = {}
    for key, entry in raw.items():
        if key.startswith("_"):  # notes such as "_units"
            continue
        try:
            presets[key] = Material(
                name=entry.get("name", key),
                E=entry.get("E"),
                nu=entry.get("nu"),
                G=entry.get("G"),
                yield_strength=entry.get("yield_strength"),
                density=entry.get("density"),
            )
        except MaterialError as err:
            raise MaterialError(f"Preset '{key}' in {Path(path).name}: {err}") from None
    return presets


def preset_names() -> list[str]:
    """Display names of all presets, for a GUI dropdown."""
    return [m.name for m in load_presets().values()]
