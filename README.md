# xtori

Tori of [Xsuite](https://xsuite.readthedocs.io) lines, 4D transverse. Every torus is computed on its own and returned as its Fourier spectrum. There are two kinds:

| | `xtori.propagative` | `xtori.invariant` |
|---|---|---|
| what | circles of the linear normal form at `start`, after one passage to `end` | invariant tori of the one-turn map at `at`: M(K(θ)) = K(θ + 2πQ) |
| cost | one tracking pass + FFT | Newton iterations (frame Newton, a few to tens of passes) |
| tells | the nonlinear content of the passage at that action | the torus at that action, and its tunes |

```python
import xtrack as xt
import xtori

line = xt.Line.from_json('lhc.json')
J = [[2., 2.], [8., 8.]]                                # actions, r = sqrt(2J) in beam sigmas

p = xtori.propagative(line, J=J)                         # one full turn from the start of the line
p = xtori.propagative(line, J=J, start='ip1', end='ip5') # element names, indices or s [m]
t = xtori.invariant(line, J=J, at='ip1')
t = xtori.invariant(line, points=[[1e-4, 0, 2e-4, 0]], at='ip1')   # tori through physical (x, px, y, py)

m = xtori.build_map(line, 'ip1')                         # large lines: build the tracker once ...
t = xtori.invariant(m, J=J)                              # ... and pass it instead of the line, as often as needed
t = xtori.invariant(m, points=[[1e-4, 0, 2e-4, 0]])

t.cx, t.cy   # c_m^(x), c_m^(y): spectra of x - i px and y - i py (normalized), harmonic m at [torus, B_x + m_x, B_y + m_y]
t.mx, t.my   # the harmonic numbers m_x, m_y along those axes
t.cm(1, 0)   # c_m = (c_m^(x), c_m^(y)) of one harmonic, for every torus
px, py = t.power()   # |c_m^(x)|^2, |c_m^(y)|^2 over the linear power: the 2D spectra of the tori studies
plt.pcolormesh(t.mx, t.my, np.log10(px[k]).T)          # torus k, m_x horizontal, m_y vertical
t.Q, t.J, t.converged, t.diagnosis, t.error
t.physical(theta_x, theta_y)        # (x, px, y, py) [m, rad] on the tori
xtori.resonances(t)                 # resonance lines that cross the footprint and their power on every torus
xtori.resonance_map(t)              # the figure of the tori and of these lines, in the plane of the amplitudes
```

## When is a torus converged?

There is one setting, `tolerance` (default 1e-6). A torus is converged when the largest harmonic of its invariance error M(K(θ)) − K(θ + 2πQ) is at most `tolerance`. This is a pure number (the coordinates are normalized), not divided by the amplitude of the torus. A torus through a point must also pass within `tolerance` of the point. `t.error` and `t.miss` hold the two values.

`t.diagnosis` is one of:

- **converged**
- **not converged**: the error stopped going down above the tolerance, also with up to 8 times the harmonics. Its last torus is kept.
- **lost**: particles were lost, or the iterations diverged.

`xtori.validate(m, t)` computes the error again on 1.5 times the angles, as an independent check.

## The resonance map

`xtori.resonance_map(t)` draws the tori in the plane of their amplitudes `t.r` = √(2J). It needs tori that cover an area of this plane, the more the better. Nothing is tracked: everything comes from the spectra and the tunes.

- **Dots:** a torus is grey, or has the colour of the line that drives it most. The strength of the colour is `share`: the harmonic of the line over the largest nonlinear harmonic of the torus. Yellow is not converged, red is lost.
- **Lines in colour:** those that drive at least one torus with a share of 0.2.
- **Lines in black:** the other lines on which the failed tori concentrate, more than beside the line (Fisher's exact test, 1 % probability to find one by chance). With few tori these lines are not found.
- **No line at all:** no resonance is strong at these amplitudes, as for the LHC line of `examples/lhc.py`.
- **Place of the lines:** the tunes are interpolated between the converged tori.

## Conventions

- **Normalized coordinates:** physical = closed orbit + √ε · W · (x, px, y, py), where ε is the geometric emittance from `nemitt` (default 2.5 µm; `nemitt=None` for unit coordinates, where `tolerance` is in the units of the line). W is exactly symplectic, comes from the one-turn matrix at the closed orbit, and has the Courant-Snyder phase.
- **Spectrum:** T(θ) = (x − i px, y − i py) = Σ_m c_m e^{i m·θ}, c_m = (c_m^(x), c_m^(y)).
- **Circles:** on a circle, x − i px = √(2Jx) e^{iθx} (same in y).
- **Actions and tunes:** these are properties of the torus, so they do not depend on W.
- **Propagative tori:**
  - At `end`, the linear harmonics are the circle turned by the phase advance (`p.mu`, units of 2π).
  - Every other harmonic is the nonlinear part of the passage at that action.
  - `p.tail` is the edge of the band, relative to the largest harmonic, as an aliasing check (raise `n_frequencies` if it is not small).
- **Points:**
  - A propagative circle through a point is the linear-normal-form circle through it.
  - An invariant torus through a point is the true torus through it (`t.J` holds the actions found).
- **Larger bands:** a torus that needs more than `n_frequencies` harmonics keeps its own larger spectrum, `t.spectrum(k)`. `t.c` (and `t.cx`, `t.cy`) puts all tori on the largest band.
- **Memory:** any number of tori in one call. They are solved in parts that fit in the free GPU and host memory.
- **4D:** the longitudinal plane is frozen (δ = 0).
- **Context:** CPU by default. Pass `context=xtori.gpu_context(device)` for a GPU (a cache directory keeps the compiled kernel between runs).

## Files

| file | content |
|---|---|
| `xtori/maps.py` | `build_map`: the line as maps in normalized coordinates, one turn and the passage start → end |
| `xtori/propagative.py` | `propagative` |
| `xtori/invariant.py` | `invariant`: groups of tori (two angles, x axis, y axis), their start, the lost tori again from a converged neighbour, larger bands; `validate` |
| `xtori/solve.py`, `newton_step.py`, `fourier.py` | the frame Newton: map calls, one step, Fourier operations |
| `xtori/resonances.py` | resonance lines from the spectra of invariant tori, and those on which the failed tori concentrate |
| `xtori/plots.py` | `resonance_map` |
| `xtori/tori.py` | the result objects, save / load |

## Tests

`python -m pytest tests`, or each file as a script (CPU, about 2 minutes, mostly kernel compilation):

- `test_propagative.py`:
  - one passage through 4 thin multipoles against the exact spectra (Σ|Δc| = 1.7e-14 in 1 plane, 3.0e-14 in 2 planes);
  - tori through points against plain tracking, for one turn and for segments (2e-16).
- `test_invariant.py`, on the Hénon 4D map:
  - tori checked by tracking (invariance 1e-13);
  - one tolerance (1e-6, 1e-9, 1e-13) for tori from actions and through points;
  - tori that need a larger band;
  - several parts against one.
- `test_resonances.py`, on tori made by hand: the line that drives the tori and the line of the failures are found, and no other one.
