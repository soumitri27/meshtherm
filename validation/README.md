# Validation

Each script checks meshtherm against a published number, or answers a question that the results raised.
Run them from the repository root, for example `python -m validation.gurses_extraction`. Each prints its
results and writes a CSV to [`results/`](results); the CSVs here are the output of the scripts as they
stand. The times are from one run on a laptop CPU with Python 3.13.

| Script | What it checks | Time |
|---|---|---|
| `fyrillas_cross_section` | Fyrillas et al. ([arXiv:2506.05988](https://arxiv.org/abs/2506.05988)), App. A and Fig. 1c: the temperature rise of the heated waveguide and the phase ratios across the column, with sensitivity cases | 6 s |
| `gurses_extraction` | Gurses et al. ([arXiv:2206.04525](https://arxiv.org/abs/2206.04525)), Sec. III: the lumped-model parameters from the published measurements | under 1 s |
| `fyrillas_fidelity` | Fyrillas et al., Fig. 1d: mean amplitude fidelity over 2000 random phase configurations of a 6-mode mesh, for each calibration rule | 51 s |
| `lift_choice` | How often the greedy 2 pi repair and the minimum-power integer program pick different lifts | 18 s |
| `target_phases` | Why arm-difference calibration wins on uniform random phases but loses on Haar-random targets | 9 s |
| `domain_width` | How far out the insulated side walls of the cross-section must sit | 10 s |

## Results

### Fyrillas et al. cross-section

The heated waveguide rises 9.94 K at 50.4 W/m against the published 9 K, and the highest rise is 14.27 K
against 12.5 K. The phase ratios of its neighbours are 0.65 times the ones digitized from Fig. 1c, and
those of the far waveguides 0.22 to 0.43 times. Refining the grid changes the temperature rise by 0.2 %
or less and no ratio by more than 4 %. With trenches 175 um deep instead of 200, the ratios come to 0.73
to 0.98 times the published ones, and with 150 um to 1.1 to 1.6 times. Moving the side walls out to
300 um cuts the ratios of the two outer waveguides by a factor of about 4.6, which takes them further
from the published values. The [main README](../README.md#validation) discusses the gap.

### Gurses et al. extraction

| Quantity | meshtherm | Paper |
|---|---|---|
| C_W, from Eq. 35 and the 56.8 kHz bandwidth | 439.9 pJ/K | 440 pJ/K |
| G_SS(1), from Eq. 36 in closed form | 4.578 uW/K | 4.57 uW/K |
| G_SS(1), from the Eq. 38 approximation | 3.545 uW/K | not stated |

The script also prints the nearest-neighbour ratio 3R / (4R + R_SS). It equals the measured power ratio
P_pi / P_pi(1) = 0.169 by construction, because G_SS(1) is solved from that ratio, so it checks the
algebra rather than the paper.

### Fig. 1d fidelity

Mean amplitude fidelity over the same 2000 configurations, with every phase uniform in [0, 2 pi).
Fyrillas et al. report 99.3 % for the restricted model.

| Geometry | None | Restricted | Arm difference only | Extended |
|---|---|---|---|---|
| Preset | 99.86 % | 99.81 % | 99.96 % | 100.00 % |
| Top of the air layer held at ambient | 99.87 % | 99.83 % | 99.96 % | 100.00 % |
| Side walls 300 um out | 99.87 % | 99.85 % | 99.89 % | 100.00 % |
| Pitch 43 um | 99.84 % | 99.78 % | 99.95 % | 100.00 % |
| Trenches 175 um deep | 99.76 % | 99.61 % | 99.94 % | 100.00 % |
| No trenches | 98.47 % | 95.26 % | 99.89 % | 100.00 % |

The greedy repair and the minimum-power lifts give identical results here, so the restricted column
stands for both. The extended rule uses 1.4 % to 5.9 % more heater power than no compensation.

### Lift choice

Six heaters in a row, each heating its neighbours by a fraction c and the next ones by c / 4, with 2000
uniform random targets for each c. Some lift is needed for 12 % of the targets at c = 2 % and for 95 %
at c = 40 %. The two methods pick different lifts for 0 % to 18 % of the targets, more often as c
grows, and where they differ the integer program saves 4 % to 13 % of the power. The script also prints
the coupling between neighbouring heaters of one column in this repository's cross-sections: 0.31 % for
the preset, 3.9 % without trenches and 8.3 % without trenches at 20 um pitch, all at the low end of the
table.

### Target phases

Amplitude infidelity at 25 um pitch without trenches, 150 targets of each kind:

| Targets | None | Arm difference only |
|---|---|---|
| Haar-random | 0.634 % | 0.693 % |
| Every phase uniform in [0, 2 pi) | 2.631 % | 0.800 % |
| Haar phi, uniform theta | 2.682 % | 0.812 % |
| Uniform phi, Haar theta | 0.613 % | 0.692 % |
| Theta uniform in [0, pi) | 0.856 % | 0.503 % |
| Theta uniform in [pi, 2 pi) | 4.359 % | 1.157 % |

With Haar theta, no compensation beats arm difference in all three layouts of the script; with theta
uniform in [0, 2 pi), arm difference wins in all three, whatever phi is. The extended rule stays below
2e-15 on every kind. [docs/theory.md](../docs/theory.md#fixing-each-mzi-is-not-enough) explains why.

### Domain width

Without trenches, side walls 13.5 um out raise the heat on the unheated arm at 25 um pitch from 5.8 % to
9.2 % of the heated arm's, and on the nearest other heated arm from 3.0 % to 7.0 %. With 200 um trenches
the unheated arm changes by 2.4 % of its value or less. Going from 300 to 600 um changes nothing by more
than about 2 %, so the layout sweep uses 300 um ([docs/theory.md](../docs/theory.md#6-domain-width),
section 6).
