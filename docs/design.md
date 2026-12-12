# meshtherm design

Date: 8 December 2026.

## Intent

Thermo-optic phase shifters heat their neighbours. In a programmable photonic mesh this thermal crosstalk shifts phases that nobody asked to shift, and the programmed unitary drifts from its target. Published work either models the heat (finite elements, lumped networks) or calibrates the crosstalk away (matrix inversion, machine-learning characterisation). meshtherm takes a cross-section layout (heater spacing, trench depth and width, oxide thicknesses) through a thermal model to the crosstalk matrix, programs the mesh through that crosstalk with a choice of calibration rules, and reports quantum-task numbers: unitary fidelity, Hong-Ou-Mandel (HOM) visibility, boson-sampling distance and the error added to a QKD interferometer, as a function of layout and of a heater power budget.

### Related public code (checked 8 Dec 2026)

- Masominia/Heat-Conduction-Solver (Rust, MIT, created 24 Nov 2026): 2D finite-volume cross-sections with trenches and undercuts, crosstalk against pitch, power for pi, step response. No mesh or quantum metric.
- Arfin005/thermo-optic-crosstalk-drive (Python, MIT, created 29 Sep 2026): 3D finite-volume model of 8x8 and 16x16 Clements meshes (pitch and heater length, no trenches), crosstalk matrix, matrix-inverse compensation with a 2 pi repair loop, unitary error, transient drive design. No HOM, boson sampling, QKD or power budget.
- denisuntila (deal.II FEM crosstalk matrices with power nonlinearity) and renisaparida (analytic resistance network for ring banks).

So the thermal solver here is a standard method, re-implemented because the chain needs it in Python; it is not the claimed contribution. What no code found does: (1) carry a trench-aware layout through to HOM visibility, boson-sampling distance and QKD interferometer error; (2) compare calibration rules on those metrics, including an extended rule that carries the phase shared by an MZI's two arms into the next column, so the mesh is exact up to output phases (the invariant-transformation idea of Fyrillas et al., Theorem 1, applied column by column); (3) program under a power budget when exact compensation does not fit; (4) check the chain against a published commercial-solver simulation (Fyrillas et al.).

### What the build changed (8 December 2026)

- The first draft's second contribution was to choose the 2 pi lifts by integer programming for the least total power and to show that less power also means less error on the bare waveguides. Both parts came out negative. With heater coupling up to 40 %, the greedy repair and the integer program pick different lifts for at most 18 % of random targets, and save 4 to 13 % of the power where they differ (`validation/results/lift_choice.csv`); on the Fig. 1d protocol they never differ. Exact phases on the heated arms (the restricted rule, `minpower`) did worse than no compensation in 24 of the 40 sweep layouts. `minpower` stays as a comparison, not as the recommended rule.
- "Arm difference only" (`diff`) solves the same equations as the static compensation in Arfin005's `drive.py`. It wins on uniform random phases (Fyrillas et al.'s protocol) and loses on Haar-random targets; `validation/target_phases.py` shows that the internal phases decide which.
- The extended rule (`extended`, the default) is exact to rounding for 0.6 to 6.4 % more heater power than no compensation, and leaves a phase on each output.
- Domain width matters without trenches: the preset's 13.5 um margins (read from the paper's Fig. 8) give 9.2 % on the unheated arm at 25 um pitch against 5.8 % with 300 um margins (`validation/domain_width.py`). The sweep uses 300 um.

Users: a photonic-chip designer comparing layouts before tape-out; a student checking how a crosstalk number turns into a fidelity number.

## Goals

1. A 2D steady-state finite-volume heat solver for a chip cross-section with layers, trenches, heaters and waveguides, on a non-uniform grid.
2. A reduced-order model: the per-unit-length coupling matrix between heaters and waveguides, computed once per cross-section, then used for any heater powers.
3. A Clements mesh with explicit phase-shifter positions (controlled heaters and the bare waveguide sections that heat reaches), a Clements decomposition, and the unitary for given phases.
4. Calibration: solve heater powers that hit the target phases with the known crosstalk, with non-negative powers and 2 pi lifts. Five rules (`docs/theory.md`, section 4): none; exact heated arms with greedy repair (lift the most negative heater until none is negative) or with the minimum-power lifts of an integer linear program (SciPy `milp`); exact arm differences; and the extended rule. A budget mode for the last three: if the exact solution exceeds the budget, the non-negative powers within the budget that minimise the phase error.
5. Metrics: amplitude fidelity (Fyrillas et al. definition), process fidelity, HOM visibility, boson-sampling total variation distance (permanents), interferometer error probability sin^2(delta/2).
6. A command line for: a cross-section run, a layout sweep, the quantum metrics, and the validation scripts.
7. Validation against published numbers (next section), each with its source.

## Non-goals

- 3D heat flow, transient (time-domain) response, temperature-dependent conductivity or resistance. The 2D model assumes heaters much longer than the cross-section scale and crosstalk only within one cross-section, the same assumption Fyrillas et al. state for their Fig. 1 simulation.
- Optical mode solving. The phase is taken from the core-averaged temperature times an effective thermo-optic coefficient given as an input.
- Machine-learning characterisation of real chips (already published by Fyrillas et al. and in arXiv:2306.00874).
- A GUI.

Anti-goals: any number in the README that the repository's code or a cited source does not produce; claiming novelty beyond what the searches support.

## Constraints

- Python 3.11 or later, NumPy, SciPy, Matplotlib only (pytest for tests; SymPy optional, test-only). Runs on a laptop CPU in seconds to minutes.
- MIT licence.

## Approaches considered

1. **Lumped network fitted to measurements** (the Gurses et al. 2022 model: heater, waveguide and substrate nodes with fitted conductances). Fast, but it needs a measured chip, cannot predict a new layout, and their own array needed the first-order coupling tuned from 4.57 to 13.2 uW/K because longer-range coupling was missing.
2. **Analytic layered-medium Green's function** (Fourier or Hankel transform over a laterally uniform stack). Exact and fast, but cannot represent trenches or undercuts, which are the layout features that matter most.
3. **2D finite-volume cross-section solver with a reduced coupling matrix** (chosen). Handles trenches, undercuts and arbitrary layer stacks; one sparse solve per heater (seconds); the resulting matrix gives every later step instantly. Limit: 2D only. Chosen because it is the only option of the three that predicts a new layout with trenches.

The Gurses lumped model is still implemented as a second input path (crosstalk from measured parameters), and its parameter extraction is reproduced as a check.

## Architecture

```
meshtherm/
  geometry.py     cross-section description: layers, trenches, heaters, waveguides, materials
  fv2d.py         finite-volume solver on a non-uniform rectilinear grid (harmonic-mean face conductance, Dirichlet bottom, adiabatic sides, adiabatic or isothermal top)
  coupling.py     coupling matrix K [K per (W/m)] from heaters to waveguide core averages; crosstalk ratios
  lumped.py       Gurses et al. 2022 lumped model and parameter extraction (exact pair solution in closed form)
  mesh.py         Clements layout with controlled and induced phase-shifter sites; decomposition; unitary
  calibrate.py    power solve with non-negative powers, 2 pi lifting and a power budget
  meshxt.py       the two cross-section phase matrices of a mesh, and the calibration rules applied column by column
  metrics.py      amplitude and process fidelity, HOM visibility, permanents, boson-sampling TVD, QKD interferometer error
  sweep.py        pitch and trench-depth sweeps to crosstalk and task errors
  plots.py        sweep figures as light and dark PNGs
  cli.py          command line
  presets/        fyrillas2025.json, with a note on where each value comes from
validation/       scripts that reproduce the published numbers and write CSV results
examples/         the layout sweep shown in the README (CSV and figures)
tests/            pytest suite
```

## Validation targets

| Check | Target | Source | Result (8 Dec 2026) |
|---|---|---|---|
| Solver against analytic solutions | 1D layered conduction; superposition; energy balance; grid convergence | Code checks | 1D stack, energy balance and reciprocity to 1e-9; strip heater within 1 % (default grid) and 0.05 % (finer grid) of the Fourier series |
| Heated waveguide temperature rise, SiN cross-section, 50.4 W/m | 9 K (max 12.5 K) | Fyrillas et al., arXiv:2506.05988, App. A | 9.94 K (max 14.27 K) |
| Crosstalk profile across six waveguides | Fig. 1c values (digitized: 0.0276, 0.0443, 0.110, 6.69, 0.112, 0.0506 rad) | Same, Fig. 1c | Ratios to waveguide 4 are 0.22 to 0.65 times the published ones; 0.73 to 0.98 times with 175 um trenches. Gap not closed. |
| Induced phases in a 6-mode Clements mesh, restricted-model compensation | Average amplitude fidelity 99.3 % over 2000 configurations | Same, Fig. 1d | 99.81 % |
| Lumped-model extraction | C_W = 440 pJ/K, G_SS(1) = 4.57 uW/K from P_pi = 10.6 mW, 56.8 kHz, P_pi(1) = 62.6 mW, G = 62.8 uW/K | Gurses et al., arXiv:2206.04525, Sec. III; Eqs. 35, 36 and 38 | 439.9 pJ/K, 4.578 uW/K |
| Quantum metrics | Permanent against brute force; HOM visibility 1 for a balanced beamsplitter; TVD 0 for identical unitaries | Code checks | Pass |

If a published number is not reproduced, the README reports the gap and the likely cause. No parameter is tuned to hit a published number without saying so. Each result comes from a script in `validation/` (see `validation/README.md`).

## Left open for the build

Grid resolution and convergence thresholds; CLI argument names; plot styling; which layout sweeps go in the README figures.
