"""Sweep figures as light and dark PNGs.

Colours are the dataviz reference palette, checked with its validator: an ordinal blue ramp for trench
depth (an ordered quantity) and categorical slots 1 to 3 for the calibration methods.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  ramp=["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
                  series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 ramp=["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"],
                 series=["#338ced", "#e76624", "#00a888"]),
}
# "extended" is not drawn: it matches every target up to output phases, so its errors are zero to rounding.
METHODS = {"none": "No compensation", "minpower": "Restricted: heated arms exact",
           "diff": "Arm difference only: each MZI exact"}
SHORT = {"none": "None", "minpower": "Restricted", "diff": "Arm difference only"}
RC = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]}
LW, MS, RING = 1.4, 5.5, 1.4  # points: about 2 px lines and 8 px markers at GitHub's display width


def _style(ax, t, log, unit):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=8, which="both")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}{unit}"))
    ax.grid(True, which="major", axis="y", color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _line(ax, rows, depth, key, scale, color, t, label):
    x, y = zip(*sorted((r["pitch_um"], scale * r[key]) for r in rows if r["trench_depth_um"] == depth))
    ax.plot(x, y, color=color, lw=LW, marker="o", ms=MS, mec=t["surface"], mew=RING, label=label)
    return x[-1], y[-1]


def _legend(fig, ax, t, **kw):
    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8,
                     title_fontsize=8, bbox_to_anchor=(0.5, 1.0), **kw)
    for text in [leg.get_title(), *leg.get_texts()]:
        text.set_color(t["ink2"])


def plot_layout(rows, path, theme="light"):
    """Heat reaching the unheated arm, and the power for a pi shift, against pitch: one line per trench depth."""
    t = THEMES[theme]
    depths = sorted({r["trench_depth_um"] for r in rows})
    if len(depths) > len(t["ramp"]):
        raise ValueError(f"at most {len(t['ramp'])} trench depths per figure")
    colors = [t["ramp"][i] for i in np.linspace(0, len(t["ramp"]) - 1, len(depths)).round().astype(int)]
    panels = [("arm_coupling", 100, True, "%", "Heat reaching the MZI's unheated arm",
               "its temperature rise as a share of the heated arm's"),
              ("p_pi_W", 1e3, False, "", "Heater power for a π phase shift (mW)",
               "the 2D model makes it the same for any heater length")]
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(8, 3.6), dpi=200, facecolor=t["surface"])
        axes = fig.subplots(1, 2)
        for ax, (key, scale, log, unit, title, sub) in zip(axes, panels):
            _style(ax, t, log, unit)
            for d, color in zip(depths, colors):
                _line(ax, rows, d, key, scale, color, t, f"{d:g} µm")
            ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=16)
            ax.text(0, 1.03, sub, transform=ax.transAxes, color=t["ink2"], fontsize=8)
            ax.set_xlabel("Waveguide pitch (µm)", color=t["ink2"], fontsize=8)
        _legend(fig, axes[0], t, title="Trench depth")
        fig.subplots_adjust(top=0.74, bottom=0.14, left=0.07, right=0.98, wspace=0.22)
        fig.savefig(path, facecolor=t["surface"])


def plot_calibration(rows, path, theme="light"):
    """Task errors per calibration method against pitch, for the shallowest and the deepest trench."""
    t = THEMES[theme]
    all_depths = sorted({r["trench_depth_um"] for r in rows})
    depths = sorted({all_depths[0], all_depths[-1]})
    metrics = [("tvd3", 100, True, "%", "Three-photon boson sampling,\ntotal variation distance"),
               ("amp_infidelity", 100, True, "%", "Amplitude infidelity"),
               ("hom_visibility", 1, False, "", "HOM visibility of a 50:50\nsplit routed across the mesh")]
    pitches = sorted({r["pitch_um"] for r in rows})
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(8, 8.4), dpi=200, facecolor=t["surface"])
        axes = fig.subplots(len(metrics), len(depths), sharex=True, sharey="row", squeeze=False)
        for i, (key, scale, log, unit, ylabel) in enumerate(metrics):
            for j, d in enumerate(depths):
                ax = axes[i, j]
                _style(ax, t, log, unit)
                ends = [(m, *_line(ax, rows, d, f"{m}_{key}", scale, c, t, label))
                        for (m, label), c in zip(METHODS.items(), t["series"])]
                if i == 0:
                    ax.set_title("No trench" if d == 0 else f"Trenches {d:g} µm deep", loc="left",
                                 color=t["ink"], fontsize=10)
                if j == 0:
                    ax.set_ylabel(ylabel, color=t["ink2"], fontsize=8)
                if i == len(metrics) - 1:
                    ax.set_xlabel("Waveguide pitch (µm)", color=t["ink2"], fontsize=8)
                if (i, j) == (0, 0):  # direct labels in the gap, where the three lines sit furthest apart
                    for m, x, y in ends:
                        ax.annotate(SHORT[m], (x, y), xytext=(7, 0), textcoords="offset points", va="center",
                                    color=t["ink"], fontsize=8, annotation_clip=False)
            if not log:
                axes[i, 0].set_ylim(0, 1.04)
        if len(pitches) <= 9:
            axes[0, 0].set_xticks(pitches)
        _legend(fig, axes[0, 0], t)
        fig.subplots_adjust(top=0.92, bottom=0.07, left=0.12, right=0.98, wspace=0.45, hspace=0.15)
        fig.savefig(path, facecolor=t["surface"])


def write_figures(rows, out_dir):
    """layout_{light,dark}.png and calibration_{light,dark}.png in out_dir; returns their paths."""
    paths = []
    for theme in THEMES:
        for name, plot in (("layout", plot_layout), ("calibration", plot_calibration)):
            paths.append(Path(out_dir) / f"{name}_{theme}.png")
            plot(rows, paths[-1], theme)
    return paths
