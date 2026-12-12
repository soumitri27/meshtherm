# How meshtherm works

This page follows one heater from its cross-section to a quantum-task number. Code references point at the
module that does each step.

## 1. Heat in one cross-section (`fv2d.py`)

The heaters and waveguides run for millimetres along the chip, far longer than the cross-section is wide,
so the model ignores heat flow along them and solves steady conduction in the plane of the cut:

    d/dx (k dT/dx) + d/dy (k dT/dy) + q = 0

Here `T` is the temperature rise above ambient, `k` is the conductivity of whatever material fills that
point, and `q` is the heater power density. A heater is a set of rectangles (three metal strips in the
`fyrillas2025` preset) carrying a total of `q` watts per metre of heater length.

Boundary conditions follow Fyrillas et al. (arXiv:2506.05988, App. A): the bottom of the silicon is held at
ambient, and the top of the air layer is insulated, because they neglect convection and radiation. The top
can be held at ambient instead (`top_bc="isothermal"`) to bracket that choice. The two sides are insulated.
An insulated side acts as a mirror, so it must sit far enough away; section 6 shows how far.

The grid is rectilinear. Cell faces fall on every layer boundary and every rectangle edge, so each cell
holds a single material. Away from them the cell size is

    h = min(h_max, h_min + growth * distance to the nearest heater or waveguide core)

with defaults `h_min` = 50 nm, `growth` = 0.25 and `h_max` = 5 um, and at least three cells between any two
faces. The conductance between two cells is the harmonic mean of their half-cell conductances, which is
exact for heat crossing a layered stack. SciPy factorises the sparse matrix once (`splu`), and the field for
each heater is then one back-substitution.

The tests in `tests/test_fv2d.py` check the solver against things known exactly: a 1D layered stack
(1e-9), energy balance with either top condition (1e-9), reciprocity (1e-9), and the Fourier-series
solution for a strip heater on a slab (within 1 % on the default grid and 0.05 % on a finer one).

## 2. From temperature to phase (`coupling.py`)

For heater `g` at 1 W/m, the average temperature rise over the core of waveguide `w` is `K[w, g]`, in
K m/W. A phase shift over a heated length `L` is

    dphi = (2 pi / lambda) (dn_eff/dT) dT L

and a heater drawing `P` watts over that length delivers `q = P / L`, so `dT = K q` and

    dphi = (2 pi / lambda) (dn_eff/dT) K P

The length cancels. The phase matrix `A = (2 pi / lambda) (dn_eff/dT) K` is in rad/W, and the power for a
pi shift, `P_pi = pi / A[g, g]`, is the same for any heater length in this model. Real heaters have ends,
so short ones need somewhat more.

`dn_eff/dT` is the mode's coefficient, which includes how much of the mode sits in the oxide. The preset
uses 2.056e-5 /K, derived from Fyrillas et al.'s own result (2 pi at 925 nm from a 9 K rise over 5 mm)
rather than from a mode solver.

## 3. The mesh (`mesh.py`)

The mesh is a Clements layout (Clements et al., Optica 3, 1460, 2016). Each Mach-Zehnder interferometer
(MZI) is

    mzi(theta, phi) = BS diag(e^(i theta), 1) BS diag(e^(i phi), 1),   BS = [[1, i], [i, 1]] / sqrt(2)

so both of its heaters sit on the upper arm `k`. The external heater (`phi`) comes first and the internal
one (`theta`) sits between the two beamsplitters. Column `c` holds MZIs on the pairs `(k, k+1)` with `k`
of the same parity as `c`, and light meets column 0 first. `decompose` is Clements's nulling procedure;
it finishes with a diagonal phase on the outputs, which the model treats as ideal.

Each column is cut twice, once through its external heaters and once through its internal ones. Every cut
has a heater on the upper arm of each of its MZIs, so even columns share one cross-section and odd
columns share another. Two phase matrices therefore describe the whole mesh. As in Fyrillas et al.'s
Fig. 1, heat does not travel from one cut to the next. A heated cut puts phase on every waveguide in it:
the heated arms, the unheated lower arms, and, in odd columns, the modes outside any MZI.

## 4. Calibration rules (`meshxt.py`, `calibrate.py`)

For one cut, let `r` be the upper arms of its MZIs, `r + 1` the lower arms, and `t` the target phases.
The heaters produce `psi = A P` on every waveguide of the cut. Powers must be non-negative, so a target
that would need negative power is raised by 2 pi ("lifted"). The rules differ in which equations they
make exact.

- `none`: each heater is driven as if it were alone, `P_g = t_g / A[r_g, g]`.
- `greedy` and `minpower`: `A[r] P = t + 2 pi n`. Every heated arm gets exactly its target, which is the
  restricted model of Fyrillas et al. `greedy` lifts the most negative power until none is negative.
  `minpower` picks the lifts `n` by integer programming (SciPy `milp`) for the least total power.
- `diff` ("arm difference only"): `(A[r] - A[r+1]) P = t + 2 pi n`. Each MZI's split and phase are exact,
  but the phase both arms share is left wherever the heat put it. The static compensation in
  Arfin005/thermo-optic-crosstalk-drive solves the same equations (`drive.py`, `diff_phases` and
  `static_powers`).
- `extended`: as `diff`, but that shared phase is carried into the next column. The identity behind it is

      diag(e^(i a), e^(i b)) = e^(i b) diag(e^(i (a - b)), 1)

  The factor `e^(i b)` is the same on both arms, so it passes through the MZI unchanged and comes out on
  both of its outputs. The next column pairs different modes, so there the carried phases differ between
  the arms of each MZI, and that cut's targets subtract the difference before solving. After the last
  column only a diagonal phase on the outputs is left: the mesh implements `D U` instead of `U`. Light
  intensities and photon counts at the outputs cannot tell the two apart. This is the invariant phase
  transformation behind the extended model of Fyrillas et al. (their Theorem 1 and the phi-remove rule).
  Because heat stays inside each cut here, solving the cuts in the order light meets them is enough.
- Power budget (`minpower`, `diff` or `extended`): when the exact solution of a cut would draw more than
  the budget, SLSQP minimises the wrapped phase error with `P >= 0` and `sum(P) <= budget`, starting
  from the scaled exact solution and from the clipped plain solve and keeping the better result.

### Fixing each MZI is not enough

Heat from a heater reaches the waveguides one pitch away, the lower arm of its own MZI among them, 1.5 to
6 times more than it reaches the heated arms two pitches away (`arm_coupling` against `heater_coupling`
in `examples/sweep.csv`). Under `none`, most of the error therefore sits on the unheated arms: each MZI's
split is off, and so is the phase it hands to the next column. `diff` drives each heated arm harder until
the split is right, which leaves the heated arm with the same error as the unheated one. The next column
pairs different modes, so that shared error becomes a phase difference there.

Whether the trade pays depends on the internal phases `theta`. Under `none` every error is proportional to
the heater powers, and so to the target phases: each heater warms the unheated arms one pitch away by
`arm_coupling` times its own phase. A `theta` between pi and 2 pi sets the same split as `2 pi - theta`
but needs more power, so it causes larger errors. At 25 um pitch without trenches, `none` leaves 4.36 %
amplitude infidelity when every `theta` is drawn from [pi, 2 pi), against 0.86 % from [0, pi)
(`validation/results/target_phases.csv`). With `theta` spread over [0, 2 pi), as in Fyrillas et al.'s
Fig. 1d protocol, `diff` wins: 99.96 % against 99.86 % amplitude fidelity on the preset
(`validation/results/fyrillas_fidelity.csv`). A Clements decomposition of a Haar-random unitary returns
`theta` below pi, and on those targets `diff` loses to `none` in all 40 layouts of the sweep.
`validation/target_phases.py` swaps `theta` and `phi` between the two kinds of target, and the `theta`
values alone decide which rule wins. `extended` removes the shared phases as well and is exact on every
kind of target.

The restricted rule fails in a different way. Exact phases on the heated arms sometimes need negative
power, because a neighbour's heat already overshoots a small target, so the rule adds 2 pi, about 2 P_pi
of extra heat. A routed beamsplitter has many targets near zero, so this happens often there, and the rule
does not model the unheated arms where much of that heat lands. Its HOM visibility falls to 0.57 at 25 um
pitch without trenches, against 0.98 with no compensation (`minpower_hom_visibility` and
`none_hom_visibility` in the sweep).

## 5. Task metrics (`metrics.py`, `sweep.py`)

- Amplitude fidelity `F_a = Tr(|U|^T |V|) / m`, with the absolute value taken entry by entry (Fyrillas et
  al., Eq. 2). It ignores phases, including the output phase `D` left by `extended`.
- Process fidelity `|Tr(U^dagger V)|^2 / m^2`. It sees every phase, `D` included.
- Boson sampling: indistinguishable photons enter modes 0 and 1, or 0, 1 and 2. Each output pattern `T`
  has probability `|Perm(U_TS)|^2 / (prod s_i! prod t_j!)`, with permanents by Ryser's formula. The
  sweep reports the total variation distance `0.5 sum |p - q|` between the target's distribution and the
  implemented one, averaged over Haar-random targets.
- HOM visibility: photons enter modes `a` and `b`, and `V = 1 - P_coinc(indistinguishable) /
  P_coinc(distinguishable)` for detectors on modes `c` and `d`. The sweep programs a 50:50 beamsplitter
  between modes 0 and `m - 1`, so both photons cross the whole mesh. An exact beamsplitter gives `V = 1`.
  Phases along each photon's path do not change `V`, so `diff` and `extended` keep `V = 1` by
  construction in this test.
- Interferometer error: a two-path interferometer, such as the phase or time-bin analyser of a QKD
  receiver, biased by a phase `delta` sends a photon to the wrong detector with probability
  `sin^2(delta / 2)`. The sweep's `qkd_error_at_pi` uses `delta = pi * arm_coupling`, the bias on a
  waveguide one pitch from a heater set to pi.

## 6. Domain width

An insulated side reflects heat back like a mirror. The preset puts the sides 13.5 um outside the outer
waveguides, as read from Fyrillas et al.'s Fig. 8, and the scripts that reproduce the paper keep that.
`validation/domain_width.py` moves the walls to 300 and 600 um. Without trenches, the close walls trap
heat: at 25 um pitch the heat on the unheated arm reads 9.2 % with 13.5 um margins and 5.8 % with 300 um,
and the heat on the nearest other heated arm 7.0 % against 3.0 %. Trenches mostly shield the waveguides
from the walls. With 200 um trenches the unheated arm changes by 2.4 % of its value or less, but the
heated-arm coupling at 25 um pitch still reads 0.69 % against 0.50 %. Going from 300 to 600 um changes
any of these by about 2 % or less, so the sweep uses 300 um margins (`--margin`); `section` and
`fidelity` accept the same option.
