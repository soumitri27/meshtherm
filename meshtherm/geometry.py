"""Chip cross-sections: layers, trenches, waveguide cores and heater strips.

Coordinates are in metres: x across the chip, y up from the heat sink at y = 0.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources

UM = 1e-6


@dataclass(frozen=True)
class Rect:
    x0: float
    x1: float
    y0: float
    y1: float
    material: str

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)


@dataclass
class CrossSection:
    width: float
    layers: list[tuple[str, float]]  # (material, thickness), bottom to top
    rects: list[Rect]  # painted over the layers in list order
    heaters: list[list[int]]  # one group of rect indices per controlled phase shifter
    waveguides: list[int]  # rect indices of the waveguide cores
    conductivity: dict[str, float]  # W/(m K) per material name
    top_bc: str = "adiabatic"  # or "isothermal" (top of the last layer held at the sink temperature)
    meta: dict = field(default_factory=dict)

    @property
    def height(self) -> float:
        return sum(t for _, t in self.layers)


def column_section(n_wg: int, heated, *, pitch, sub, box, core_w, core_h, clad, air,
                   heater_w, heater_h, heater_gap, n_strips, strip_pitch,
                   trench_w, trench_depth, margin, k, top_bc="adiabatic") -> CrossSection:
    """Cross-section through one column of a mesh: n_wg parallel waveguides at `pitch`.

    Heater strips sit `heater_gap` above the core top of each waveguide listed in `heated`.
    Trenches (air) are centred between neighbouring waveguides and cut `trench_depth` down
    from the oxide top, through the oxide and into the substrate if deep enough.
    """
    oxide = box + core_h + clad
    y_core0 = sub + box
    y_core1 = y_core0 + core_h
    y_ox_top = sub + oxide
    if trench_depth > y_ox_top:
        raise ValueError("trench deeper than the chip")
    if heater_gap + heater_h > clad:
        raise ValueError("heater does not fit inside the cladding")
    rects: list[Rect] = []
    if trench_depth > 0:
        for j in range(n_wg - 1):
            xc = margin + (j + 0.5) * pitch
            rects.append(Rect(xc - trench_w / 2, xc + trench_w / 2, y_ox_top - trench_depth, y_ox_top, "air"))
    waveguides = []
    for j in range(n_wg):
        xc = margin + j * pitch
        waveguides.append(len(rects))
        rects.append(Rect(xc - core_w / 2, xc + core_w / 2, y_core0, y_core1, "core"))
    heaters = []
    for j in heated:
        xc = margin + j * pitch
        group = []
        for s in range(n_strips):
            xs = xc + (s - (n_strips - 1) / 2) * strip_pitch
            group.append(len(rects))
            rects.append(Rect(xs - heater_w / 2, xs + heater_w / 2,
                              y_core1 + heater_gap, y_core1 + heater_gap + heater_h, "heater"))
        heaters.append(group)
    trenches = [r for r in rects if r.material == "air"]
    for r in rects:
        if r.material != "air" and any(r.x0 < t.x1 and t.x0 < r.x1 for t in trenches):
            raise ValueError(f"a {r.material} at x = {(r.x0 + r.x1) / 2 * 1e6:.2f} um overlaps a trench; "
                             "increase the pitch or narrow the trenches")
    return CrossSection(width=2 * margin + (n_wg - 1) * pitch,
                        layers=[("substrate", sub), ("oxide", oxide), ("air", air)],
                        rects=rects, heaters=heaters, waveguides=waveguides,
                        conductivity=dict(k), top_bc=top_bc,
                        meta={"pitch": pitch, "heated": list(heated)})


_LENGTH_KEYS = {"pitch", "sub", "box", "core_w", "core_h", "clad", "air", "heater_w", "heater_h",
                "heater_gap", "strip_pitch", "trench_w", "trench_depth", "margin"}


def load_preset(name: str) -> dict:
    """Read meshtherm/presets/<name>.json (lengths in micrometres) and return SI values.

    Returns {"geometry": kwargs for column_section, "wavelength": m, "dn_dT": 1/K, "source": str, ...}.
    """
    text = resources.files("meshtherm.presets").joinpath(f"{name}.json").read_text(encoding="utf-8")
    raw = json.loads(text)
    geo = {key: (val * UM if key in _LENGTH_KEYS else val) for key, val in raw["geometry"].items()}
    geo["k"] = dict(raw["k"])
    out = {key: val for key, val in raw.items() if key not in ("geometry", "k", "wavelength_nm")}
    out["geometry"] = geo
    out["wavelength"] = raw["wavelength_nm"] * 1e-9
    return out
