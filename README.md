# meshtherm

meshtherm estimates how much the heat from thermo-optic phase shifters will spoil a programmable photonic
mesh, starting from a drawing of the chip's cross-section. It solves steady heat flow in that
cross-section, turns the temperatures into the phase each heater puts on every waveguide, programs a
Clements mesh through those heaters with one of five calibration rules, and reports what is left over as
amplitude and process fidelity and as errors in quantum tasks: two- and three-photon boson sampling,
Hong-Ou-Mandel (HOM) interference, and the bit error of a QKD interferometer.

It is research code. Where published papers give numbers it is checked against them (see Validation). It
has not been compared with a measured chip.

## Results

The numbers in this section come from `meshtherm sweep --out examples`, which takes about two and a half
minutes on a laptop. The run covers a 6-mode mesh in the silicon nitride stack of Fyrillas et al.
([arXiv:2506.05988](https://arxiv.org/abs/2506.05988)) at 925 nm: pitches from 25 to 60 um, trench
depths from 0 to 200 um, and 100 Haar-random target unitaries per layout. The simulated chip's insulated
side walls sit 300 um outside the outer waveguides (see [Domain width](docs/theory.md#6-domain-width)).
Every number is in [`examples/sweep.csv`](examples/sweep.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/layout_dark.png">
  <img src="examples/layout_light.png" alt="Two line charts against waveguide pitch, one line per trench depth from 0 to 200 um. Left: the heat reaching an MZI's unheated arm falls with pitch and with trench depth, from 5.8 % with no trench at 25 um pitch to 0.7 % with 200 um trenches at 60 um. Right: the power for a pi phase shift stays at 141 mW without trenches and falls with deeper trenches and smaller pitch, to 77 mW with 200 um trenches at 25 um pitch.">
</picture>

Deep trenches lower the crosstalk and the heater power together. At 25 um pitch, trenches 200 um deep cut
the heat that reaches an MZI's unheated arm from 5.8 % to 2.3 % of the heated arm's, and the power for a
pi phase shift from 141 mW to 77 mW. For an interferometer arm in a QKD receiver one pitch from a heater
set to pi, that is the difference between adding 0.83 % and 0.13 % to the bit error. Without trenches
the power for pi does not depend on pitch. With trenches it falls as the waveguides move closer, because
each heater then sits on a narrower strip of oxide and silicon between two trenches.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/calibration_dark.png">
  <img src="examples/calibration_light.png" alt="Six line charts against waveguide pitch in two columns, no trench and 200 um trenches, and three rows: three-photon boson-sampling distance, amplitude infidelity and HOM visibility. Lines show no compensation, the restricted rule and the arm-difference-only rule. Without trenches the restricted rule has the largest errors in the first two rows and its HOM visibility falls to 0.57 at 25 um pitch, while the other two stay near 1. With 200 um trenches no compensation and the restricted rule almost coincide in the first two rows, where arm difference only has the largest errors, and the restricted rule's HOM visibility is 0.93 at 25 um pitch.">
</picture>

Partial compensation often does worse than none. The restricted rule makes the phase on every heated arm
exact, as in the restricted model of Fyrillas et al. It loses to no compensation on amplitude fidelity in
24 of the 40 layouts, every layout with trenches 100 um deep or shallower. It does not model the unheated
arms, yet to keep every power non-negative it sometimes raises a target by 2 pi, which costs about 2 P_pi
of extra heat and warms those arms too. When the mesh is set to a 50:50 beamsplitter between its outer
modes, the HOM visibility under this rule falls to 0.57 at 25 um pitch without trenches; with no
compensation it is 0.98.

The arm-difference rule makes each MZI exact instead. The static compensation in
[Arfin005/thermo-optic-crosstalk-drive](https://github.com/Arfin005/thermo-optic-crosstalk-drive) solves
the same equations. On these Haar-random targets it loses to no compensation on amplitude fidelity in all
40 layouts. On the uniform random phases of Fyrillas et al.'s Fig. 1d it wins. Swapping phases between the
two kinds of target shows that the MZIs' internal phases decide which rule comes out ahead
([`validation/target_phases.py`](validation/target_phases.py); the reason is in
[docs/theory.md](docs/theory.md#fixing-each-mzi-is-not-enough)).

The extended rule makes each MZI exact and then moves the phase that the MZI's two arms share into the
next column's targets, which is the idea behind the extended model of Fyrillas et al. (their Theorem 1).
Its amplitude infidelity and boson-sampling distances are below 3e-15 in every layout, which is rounding
error, its HOM visibility is 1, and it draws 0.6 % to 6.4 % more heater power than no compensation. The
figure leaves it out because zero has no place on a log axis. The mesh then implements the target up to a
phase on each output, so this rule suits tasks that measure light intensity or count photons at the
outputs (see Limits).

## Install

Python 3.11 or later. From a clone of this repository:

```
pip install -e .          # NumPy, SciPy, Matplotlib
pip install -e ".[test]"  # adds pytest
pytest
```

## Use

```
meshtherm section --pitch 25 --trench-depth 0 --margin 300
```

prints the phase one heater puts on every waveguide of a column (pitch, trench depth and margin in um;
anything left out comes from the `fyrillas2025` preset):

```
fyrillas2025: pitch 25 um, trench depth 0 um, heater on waveguide 3 (counted from 0)
waveguide   dT per W/m (K m/W)   ratio to heated   phase (rad/W)
        0            0.0036649           0.02291         0.51182
        1            0.0047192           0.02951         0.65907
        2            0.0093118           0.05822          1.3005
        3              0.15994           1.00000          22.337
        4            0.0093149           0.05824          1.3009
        5            0.0047291           0.02957         0.66045
P_pi = 140.6 mW for any heater length (dn/dT 2.056e-05 /K at 925 nm)
```

```
meshtherm fidelity --pitch 25 --trench-depth 0 --margin 300 --samples 50 --method minpower
```

```
50 Haar-random targets, 6 modes, method minpower
amplitude fidelity 98.8519% (sd 0.432%), process fidelity 74.3099%, mean total power 2.914 W
```

`--method` takes `none`, `greedy`, `minpower`, `diff` or `extended` (the default), and `--budget` caps
the heater power of each cross-section in watts. `meshtherm sweep` writes the CSV and the two figures
above in light and dark versions, and `meshtherm gurses` repeats the parameter extraction of Gurses et al. Run any command with
`--help` for its options.

## Validation

The solver is tested against cases with known answers (`tests/test_fv2d.py`): a 1D layered stack and
energy balance to 1e-9, reciprocity to 1e-9, and the Fourier-series solution for a strip heater within
1 % on the default grid and 0.05 % on a finer one. The rest is checked against two papers. Each row has a
script in [`validation/`](validation/README.md) that writes its numbers to `validation/results/`.

| Quantity | Published | meshtherm | Source |
|---|---|---|---|
| Temperature rise of the heated waveguide at 50.4 W/m | 9 K | 9.94 K | Fyrillas et al., App. A |
| Highest temperature rise | 12.5 K | 14.27 K | same |
| Phase on waveguides 3 and 5, relative to the heated waveguide 4 | 0.01649, 0.0168 | 0.01072, 0.01095 | same, Fig. 1c (digitized) |
| Phase on waveguides 1, 2 and 6, relative to waveguide 4 | 0.00413, 0.00662, 0.00756 | 0.00089, 0.00233, 0.00328 | same, Fig. 1c (digitized) |
| Mean amplitude fidelity, restricted model, 2000 uniform random configurations | 99.3 % | 99.81 % | same, Fig. 1d |
| Thermal capacitance C_W | 440 pJ/K | 439.9 pJ/K | Gurses et al., Sec. III |
| Substrate conductance G_SS(1) | 4.57 uW/K | 4.578 uW/K | same |

meshtherm reproduces the Gurses et al. extraction from the paper's measured values. The paper calls its
Eq. 36 transcendental and says it can be solved numerically. It factorises to a closed form, which a test
checks symbolically when SymPy is installed. The Eq. 38 approximation would give 3.54 uW/K, so the
published 4.57 comes from the exact equation.

The Fyrillas et al. cross-section does not match as closely, and the gap has not been closed. Here the
heated waveguide runs 10 % hotter, the phase ratios of its nearest neighbours are 0.65 times the
published ones, and those of the far waveguides 0.22 to 0.43 times. Of the settings tried, the one that
brings the ratios closest to the published ones is how much silicon is left under the trenches: with
trenches 175 um deep instead of 200, the five ratios come to 0.73 to 0.98 times the published ones, and
with 150 um to 1.1 to 1.6 times (`validation/results/fyrillas_cross_section.csv`). Other details are
uncertain too. The paper gives the waveguide pitch as 45 um in the text but 43 um in a drawing marked not
to scale, the heater height comes from that drawing, and the paper computes the phase from the mode's
effective index at each temperature (Lumerical FDE) where meshtherm uses one effective coefficient. The
lower crosstalk is consistent with the higher Fig. 1d fidelity. No parameter has been fitted to a
published number; the one value derived from the paper, dn_eff/dT, comes from its stated 9 K rise for 2
pi.

On the same 2000 configurations the extended rule reaches 100.0000 % in every variant of the geometry.
In Fyrillas et al.'s 12-mode simulations (Fig. 4d), square crosstalk matrices give 100 %, and reducing a
rectangular matrix to an invertible square one recovers that accuracy.

## Limits

- The model is 2D. Heat does not flow along the waveguides or from one column's cut to the next. Real
  heaters have ends, and heat that spreads along the chip couples neighbouring columns; Fyrillas et al.
  make the same simplification for their Fig. 1 and note it.
- The calibration rules know the phase matrix exactly. On a chip it has to be measured, and every rule,
  the extended one included, is only as good as that measurement.
- Steady state only, constant thermal conductivities, and one effective thermo-optic coefficient in place
  of a mode solver. Beamsplitters are perfect and lossless, so heat is the only error.
- The extended rule leaves a phase on each output. Intensity measurements and photon counting cannot see
  it, but a phase-sensitive stage after the mesh would. Its process fidelity ranges from 87.2 % to 99.5 %
  over the sweep, against 86.1 % to 99.7 % with no compensation, and is the higher of the two in only 8
  of the 40 layouts. Phase shifters on the outputs could remove that phase, but meshtherm does not model
  them: it treats the output phases as ideal.
- Six modes and at most three photons; permanents get expensive quickly as photons are added.
- The QKD number is the error from one phase bias in one interferometer. It is not a key-rate model.
- The geometry is built from rectangles, and a trench is air from the top surface down to a set depth.

## Related work

- Fyrillas et al., "Resource-efficient crosstalk mitigation for the high-fidelity operation of photonic
  integrated circuits with induced phase shifters", arXiv:2506.05988 (2025): the restricted and extended
  crosstalk models, machine-learning characterisation of real chips, and the cross-section reproduced here.
- Gurses, Fatemi, Khachaturian and Hajimiri, IEEE JSTQE (2022), arXiv:2206.04525: a lumped thermal model
  of a large phase-shifter array; its parameter extraction is reproduced in `meshtherm gurses`.
- Clements et al., Optica 3, 1460 (2016): the mesh layout and decomposition.
- [Arfin005/thermo-optic-crosstalk-drive](https://github.com/Arfin005/thermo-optic-crosstalk-drive) (MIT):
  a 3D finite-volume model of 8x8 and 16x16 silicon Clements meshes and transient drive design.
- [Masominia/Heat-Conduction-Solver](https://github.com/Masominia/Heat-Conduction-Solver) (MIT, Rust): 2D
  cross-sections with trenches and undercuts, and crosstalk against pitch.
- [denisuntila/photonic-computing-project-nonlinear-thermal-crosstalk](https://github.com/denisuntila/photonic-computing-project-nonlinear-thermal-crosstalk):
  finite-element crosstalk matrices with a power nonlinearity.
- [renisaparida/thermal-crosstalk](https://github.com/renisaparida/thermal-crosstalk) (MIT): an analytic
  thermal-resistance network for ring-resonator banks.

None of the public code found in a search in December 2026 takes a cross-section layout through to
boson-sampling, HOM or QKD errors. meshtherm adds that chain; its heat solver and calibration rules follow
published methods.

More detail: [docs/theory.md](docs/theory.md) for the model, [docs/design.md](docs/design.md) for the
design decisions, and [validation/README.md](validation/README.md) for the checks.

## Licence

MIT. See [LICENSE](LICENSE).
