# %% HL-LHC beam 1 at top energy: invariant tori at IP1 from actions and through points. Run cell by cell (VS Code
# interactive window, Jupyter): the first two cells build the tracker ONCE, every later cell is a study on it.
import numpy as np
import matplotlib.pyplot as plt
import xobjects as xo
import xtrack as xt
import xtori

LINE = '../../Tori_testing/lattices/lhc/lhc_top_b1_oct0.json'     # an Xsuite line (json)
CONTEXT = xo.ContextCpu(omp_num_threads=16)     # or a GPU: xtori.gpu_context(2, cache='.cache') (the kernel of a new
                                                # kind of line compiles in about 15 min and 18 GB, then stays in cache)

# %% The tracker, once (minutes on a large line). Run this cell again only to change the line, the place or the context
line = xt.Line.from_json(LINE)
lhc = xtori.build_map(line, 'ip1', context=CONTEXT)

# %% Study 1: the diagonal r_x = r_y up to 6 sigma
r = 6*np.arange(1, 11)/10
diagonal = xtori.invariant(lhc, J=np.stack([r**2/2, r**2/2], axis=1), tolerance=1e-6)
print(diagonal.diagnosis, diagonal.Q)

# %% Study 2: the tori through physical points (x, px, y, py) at IP1, the same tracker and the same tolerance
points = diagonal.physical(1., 2.)[:, :5].T
through = xtori.invariant(lhc, points=points, tolerance=1e-6)
print('actions found', through.J[:, 0], 'distance to the points [sigma]', through.miss)

# %% Study 3: circles after one turn (propagative tori: no Newton)
circles = xtori.propagative(lhc, J=diagonal.J)


# %% Plot: the largest nonlinear harmonic of x - i px relative to the linear one, against the amplitude
def nonlinear(tori):
    Bx, By = tori.band
    cx = np.abs(tori.cx)                    # |c_m^(x)|
    cx[:, Bx+1, By] = 0
    return cx.max(axis=(1, 2))/np.abs(tori.cm(1, 0)[:, 0])


fig, ax = plt.subplots(figsize=(6, 4.5), layout='constrained')
for tori, name in ((circles, 'propagative, one turn'), (diagonal, 'invariant')):
    ax.semilogy(r, nonlinear(tori), 'o-', label=name)
ax.set(xlabel='r_x = r_y [sigma]', ylabel='largest nonlinear harmonic / linear', title='HL-LHC b1, octupoles off')
ax.legend()
fig.savefig('lhc.png', dpi=130)

# %% Study 4: the resonance map, 400 tori up to 6 sigma on 20 rays
r, angle = np.meshgrid(6*np.arange(1, 21)/20, np.radians(90*(np.arange(20)+.5)/20))
J = np.stack([(r*np.cos(angle)).ravel()**2/2, (r*np.sin(angle)).ravel()**2/2], axis=1)
tori = xtori.invariant(lhc, J=J, tolerance=1e-6)
ax = xtori.resonance_map(tori, size=20)
ax.figure.savefig('lhc_resonances.png', dpi=130)
