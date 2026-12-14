"""Tkinter panel for choosing the model's material.

Place it in the main window like any other widget:

    from fe_tool.gui.material_panel import MaterialPanel

    panel = MaterialPanel(root, on_change=my_callback)
    panel.pack(fill="x")
    ...
    material = panel.get_material()   # a Material, or None if the input is invalid

Behaviour:
  * The dropdown lists the preset materials plus "Custom".
  * Choosing a preset fills in E, nu, G and yield strength.
  * Editing any box switches the dropdown to "Custom".
  * Of E, nu and G, the two boxes edited most recently are the inputs;
    the third is calculated and marked "calculated".
  * Invalid input shows a red message under the boxes; nothing pops up.

Try it on its own with:  python -m fe_tool.gui.material_panel
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from fe_tool.materials import Material, MaterialError, complete_properties, preset_names

CUSTOM = "Custom"
CUSTOM_NAME = "Custom material"
ELASTIC = ("E", "nu", "G")  # any two of these determine the third

LABELS = {
    "E": "Young's modulus E (MPa)",
    "nu": "Poisson's ratio ν",
    "G": "Shear modulus G (MPa)",
    "yield_strength": "Yield strength (MPa)",
}

OK_COLOR = "#1a7f37"
ERROR_COLOR = "#c62828"


def _fmt(value: float | None) -> str:
    """Show values with 6 significant figures: 200000, 0.3, 76923.1."""
    return "" if value is None else f"{value:.6g}"


class MaterialPanel(ttk.LabelFrame):
    """A framed block with a preset dropdown and E / nu / G / yield strength boxes."""

    def __init__(
        self,
        master,
        on_change: Callable[[Material | None], None] | None = None,
        initial: str | None = None,     # preset to start on; None = the first one in the list
        **kwargs,
    ):
        kwargs.setdefault("text", "Material")
        kwargs.setdefault("padding", 10)
        super().__init__(master, **kwargs)

        self._on_change = on_change
        self._material: Material | None = None
        self._updating = False          # True while the code (not the user) fills boxes
        self._inputs = ["E", "nu"]      # the two elastic boxes treated as inputs, oldest first

        ttk.Style(self).configure("Calculated.TEntry", foreground="gray40")

        # --- dropdown ---
        self.choice = tk.StringVar()
        ttk.Label(self, text="Material").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.combo = ttk.Combobox(
            self, textvariable=self.choice, state="readonly", width=24,
            values=[*preset_names(), CUSTOM],
        )
        self.combo.grid(row=0, column=1, columnspan=2, sticky="we", pady=(0, 8))
        self.combo.bind("<<ComboboxSelected>>", lambda _event: self.select(self.choice.get()))

        # --- property boxes ---
        self.vars: dict[str, tk.StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        self._tags: dict[str, ttk.Label] = {}
        for row, key in enumerate(LABELS, start=1):
            var = tk.StringVar()
            ttk.Label(self, text=LABELS[key]).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
            entry = ttk.Entry(self, textvariable=var, width=14)
            entry.grid(row=row, column=1, sticky="we", pady=2)
            tag = ttk.Label(self, text="", foreground="gray40")
            tag.grid(row=row, column=2, sticky="w", padx=(6, 0))
            var.trace_add("write", lambda *_args, k=key: self._on_box_edited(k))
            self.vars[key], self.entries[key], self._tags[key] = var, entry, tag

        # --- status line ---
        self.status = ttk.Label(self, text="", wraplength=340, justify="left")
        self.status.grid(row=len(LABELS) + 1, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.columnconfigure(1, weight=1)
        self.select(initial if initial is not None else preset_names()[0])

    # ------------------------------------------------------------------ public

    def get_material(self) -> Material | None:
        """The material currently described by the panel, or None if the input is invalid."""
        return self._material

    def select(self, name: str) -> None:
        """Choose a preset by name (or key, e.g. 'steel'), or 'Custom' to keep the current values."""
        if name == CUSTOM:
            self.choice.set(CUSTOM)
            self._recalculate()
            return
        material = Material.preset(name)  # raises MaterialError for unknown names
        self.choice.set(material.name)
        self._inputs = ["E", "nu"]
        self._fill({"E": material.E, "nu": material.nu, "G": material.G,
                    "yield_strength": material.yield_strength})
        self._show_calculated("G")
        self._set_material(material, None)

    # ----------------------------------------------------------------- internal

    def _on_box_edited(self, key: str) -> None:
        if self._updating:
            return
        self.choice.set(CUSTOM)
        if key in ELASTIC:
            if key in self._inputs:
                self._inputs.remove(key)
            self._inputs.append(key)
            self._inputs = self._inputs[-2:]
        self._recalculate()

    def _recalculate(self) -> None:
        """Use the two input boxes to fill in the third and build the material."""
        calculated = next(k for k in ELASTIC if k not in self._inputs)
        given = {k: self.vars[k].get() for k in self._inputs}
        self._show_calculated(calculated)
        try:
            E, nu, G = complete_properties(**given)
        except MaterialError as err:
            self._fill({calculated: None})  # nothing valid to calculate from
            self._set_material(None, str(err))
            return
        self._fill({calculated: {"E": E, "nu": nu, "G": G}[calculated]})
        try:
            material = Material(CUSTOM_NAME, E=E, nu=nu, G=G,
                                yield_strength=self.vars["yield_strength"].get())
        except MaterialError as err:  # e.g. yield strength blank or invalid
            self._set_material(None, str(err))
            return
        self._set_material(material, None)

    def _fill(self, values: dict[str, float | None]) -> None:
        """Put values into boxes without treating it as user typing."""
        self._updating = True
        try:
            for key, value in values.items():
                self.vars[key].set(_fmt(value))
        finally:
            self._updating = False

    def _show_calculated(self, calculated: str) -> None:
        for key in ELASTIC:
            is_calc = key == calculated
            self._tags[key].configure(text="calculated" if is_calc else "")
            self.entries[key].configure(style="Calculated.TEntry" if is_calc else "TEntry")

    def _set_material(self, material: Material | None, error: str | None) -> None:
        self._material = material
        if error:
            self.status.configure(text=f"✗ {error}", foreground=ERROR_COLOR)
        else:
            self.status.configure(text="✓ Ready", foreground=OK_COLOR)
        if self._on_change is not None:
            self._on_change(material)


def _demo() -> None:
    """Open the panel in its own window, with a button that prints the properties."""
    root = tk.Tk()
    root.title("Material panel")
    panel = MaterialPanel(root)
    panel.pack(padx=12, pady=12, fill="x")

    def print_material():
        m = panel.get_material()
        if m is None:
            print("No valid material: fix the red message first.")
            return
        print(f"\n{m.name}")
        print(f"  Young's modulus E = {m.E:.6g} MPa")
        print(f"  Poisson's ratio ν = {m.nu:.6g}")
        print(f"  Yield strength    = {m.yield_strength:.6g} MPa")

    ttk.Button(root, text="Print properties", command=print_material).pack(pady=(0, 12))
    root.mainloop()


if __name__ == "__main__":
    _demo()
