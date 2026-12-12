import csv
import subprocess
import sys

import numpy as np

from meshtherm.geometry import load_preset
from meshtherm.metrics import hom_visibility
from meshtherm.sweep import routed_beamsplitter, sweep

UM = 1e-6


def test_routed_beamsplitter_is_ideal_hom():
    assert hom_visibility(routed_beamsplitter(6), 0, 5, 0, 5) == 1.0


def test_sweep_rows_and_skips():
    rows, skipped = sweep(load_preset("fyrillas2025"), [20 * UM, 45 * UM], [200 * UM], m=4, samples=3)
    assert [(r["pitch_um"], r["trench_depth_um"]) for r in rows] == [(45.0, 200.0)]
    assert len(skipped) == 1 and skipped[0][:2] == (20.0, 200.0)  # heater strips would sit in the trench
    row = rows[0]
    assert 0 < row["arm_coupling"] < 0.1 and 0 < row["qkd_error_at_pi"] < 0.01
    for method in ("none", "minpower", "diff"):
        assert 0 < row[f"{method}_amp_infidelity"] < 0.05
        assert 0 <= row[f"{method}_tvd3"] < 0.2 and 0.9 < row[f"{method}_hom_visibility"] <= 1
    assert all(np.isfinite(v) for v in row.values())


def test_cli_section_runs():
    out = subprocess.run([sys.executable, "-m", "meshtherm.cli", "section", "--preset", "fyrillas2025"],
                         capture_output=True, text=True, check=True).stdout
    assert "P_pi" in out


def test_cli_sweep_writes_csv_and_figures(tmp_path):
    subprocess.run([sys.executable, "-m", "meshtherm.cli", "sweep", "--modes", "4", "--samples", "2",
                    "--pitch-range", "45,60", "--depths", "0,200", "--out", str(tmp_path)],
                   capture_output=True, text=True, check=True)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["calibration_dark.png", "calibration_light.png", "layout_dark.png", "layout_light.png",
                     "sweep.csv"]
    for name in names[:-1]:
        assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rows = list(csv.DictReader((tmp_path / "sweep.csv").open()))
    assert len(rows) == 4 and {r["margin_um"] for r in rows} == {"300.0"}  # the sweep's wide-domain default
