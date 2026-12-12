"""meshtherm command line: section, fidelity, sweep, gurses."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .coupling import coupling_matrix, p_pi, phase_matrix
from .geometry import column_section, load_preset
from .lumped import gurses_table
from .mesh import decompose, haar
from .meshxt import METHODS, implement, section_matrices
from .metrics import amplitude_fidelity, process_fidelity

UM = 1e-6
MARGIN_HELP = ("um from the outer waveguides to the insulated domain sides. The fyrillas2025 preset's 13.5 um "
               "copies the paper's simulation; without trenches, walls that close reflect heat back and "
               "inflate the crosstalk")


def _values(text):
    """'20:60:5' (inclusive) or '0,50,200', micrometres -> metres."""
    if ":" in text:
        a, b, step = map(float, text.split(":"))
        return [v * UM for v in np.arange(a, b + step / 2, step)]
    return [float(v) * UM for v in text.split(",")]


def _preset(args):
    p = load_preset(args.preset)
    for key in ("pitch", "trench_depth", "margin"):
        if getattr(args, key, None) is not None:
            p["geometry"] = dict(p["geometry"], **{key: getattr(args, key) * UM})
    return p


def cmd_section(args):
    p = _preset(args)
    h = args.modes // 2 if args.heated is None else args.heated
    K = coupling_matrix(column_section(args.modes, [h], **p["geometry"]))
    A = phase_matrix(K, p["wavelength"], p["dn_dT"])
    g = p["geometry"]
    print(f"{args.preset}: pitch {g['pitch'] / UM:g} um, trench depth {g['trench_depth'] / UM:g} um, "
          f"heater on waveguide {h} (counted from 0)")
    print("waveguide   dT per W/m (K m/W)   ratio to heated   phase (rad/W)")
    for j in range(args.modes):
        print(f"{j:9d}   {K[j, 0]:18.5g}   {K[j, 0] / K[h, 0]:15.5f}   {A[j, 0]:13.5g}")
    print(f"P_pi = {p_pi(A, h, 0) * 1e3:.1f} mW for any heater length "
          f"(dn/dT {p['dn_dT']:.4g} /K at {p['wavelength'] * 1e9:.0f} nm)")


def cmd_fidelity(args):
    A = section_matrices(_preset(args), args.modes)
    rng = np.random.default_rng(args.seed)
    Fa, Fp, W = [], [], []
    for _ in range(args.samples):
        U = haar(args.modes, rng)
        V, w = implement(decompose(U), A, args.method, args.budget)
        Fa.append(amplitude_fidelity(U, V))
        Fp.append(process_fidelity(U, V))
        W.append(w)
    print(f"{args.samples} Haar-random targets, {args.modes} modes, method {args.method}"
          + (f", budget {args.budget} W per cross-section" if args.budget else ""))
    print(f"amplitude fidelity {np.mean(Fa):.4%} (sd {np.std(Fa):.3%}), process fidelity {np.mean(Fp):.4%}, "
          f"mean total power {np.mean(W):.3f} W")


def cmd_sweep(args):
    from .plots import write_figures  # matplotlib loads only for this command
    from .sweep import sweep

    rows, skipped = sweep(_preset(args), _values(args.pitch_range), _values(args.depths), m=args.modes,
                          samples=args.samples, seed=args.seed)
    for p, d, reason in skipped:
        print(f"skipped pitch {p:g} um, trench depth {d:g} um: {reason}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out / 'sweep.csv'} ({len(rows)} layouts)")
    for path in write_figures(rows, out):
        print(f"wrote {path}")


def cmd_gurses(args):
    for quantity, ours, paper, where in gurses_table():
        ref = "" if paper is None else f"   paper {paper:.4g} ({where})"
        print(f"{quantity:58s} {ours:9.4g}{ref}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meshtherm", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def layout(p):
        p.add_argument("--preset", default="fyrillas2025")
        p.add_argument("--modes", type=int, default=6)
        p.add_argument("--trench-depth", type=float, help="um, overrides the preset")
        p.add_argument("--margin", type=float, help=MARGIN_HELP + " (default: the preset's)")
        return p

    s = layout(sub.add_parser("section", help="crosstalk of one heater across a column cross-section"))
    s.add_argument("--pitch", type=float, help="um, overrides the preset")
    s.add_argument("--heated", type=int, help="waveguide index of the heater (default: middle)")
    s.set_defaults(func=cmd_section)

    f = layout(sub.add_parser("fidelity", help="mean fidelity over Haar-random targets"))
    f.add_argument("--pitch", type=float, help="um, overrides the preset")
    f.add_argument("--samples", type=int, default=200)
    f.add_argument("--method", choices=METHODS, default="extended")
    f.add_argument("--budget", type=float, help="W per cross-section (methods minpower, diff and extended)")
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(func=cmd_fidelity)

    w = sub.add_parser("sweep", help="pitch and trench-depth sweep to CSV and figures")
    w.add_argument("--preset", default="fyrillas2025")
    w.add_argument("--modes", type=int, default=6)
    w.add_argument("--margin", type=float, default=300.0, help=MARGIN_HELP + " (default: 300)")
    w.add_argument("--pitch-range", default="25:60:5", help="um, start:stop:step (inclusive) or a,b,c")
    w.add_argument("--depths", default="0,50,100,150,200", help="trench depths, um")
    w.add_argument("--samples", type=int, default=100)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--out", default="sweep_out")
    w.set_defaults(func=cmd_sweep)

    sub.add_parser("gurses", help="Gurses et al. lumped-model extraction").set_defaults(func=cmd_gurses)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
