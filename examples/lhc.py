# %% HL-LHC beam 1 at top energy (no errors, octupoles off): propagative tori IP1 -> IP5 and over one turn, and
# invariant tori at IP1. Run cell by cell, or as a script.
# A GPU context compiles the tracking kernel once (about 15 min, 18 GB of memory); xtori.gpu_context(device, cache=...)
# keeps it on disk for the next runs.
import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt
import xtori

# %% Settings
LINE = '../../Tori_testing/lattices/lhc/lhc_top_b1_oct0.json'     # an Xsuite line (json)
CONTEXT = None                      # None: CPU; xtori.gpu_context(2, cache='.cache') for GPU 2
r = 6*np.arange(1, 11)/10           # amplitudes [sigma] on the diagonal r_x = r_y
J = np.stack([r**2/2, r**2/2], axis=1)

line = xt.Line.from_json(LINE)

# %% Propagative: circles at IP1, after IP1 -> IP5 and after one turn. Invariant: tori at IP1
ip1_ip5 = xtori.propagative(line, J=J, start='ip1', end='ip5', n_frequencies=41, context=CONTEXT)
turn = xtori.propagative(line, J=J, start='ip1', n_frequencies=41, context=CONTEXT)
inv = xtori.invariant(line, J=J, at='ip1', n_frequencies=41, um_limit=.5, context=CONTEXT)

# %% Plot: the largest nonlinear harmonic of x - i px relative to the linear one, against the amplitude
def nonlinear(tori):
    B = tori.band
    c = np.abs(tori.c[:, 0])
    linear = c[:, B[0]+1, B[1]].copy()
    c[:, B[0]+1, B[1]] = 0
    return c.max(axis=(1, 2))/linear

fig, ax = plt.subplots(figsize=(6, 4.5), layout='constrained')
for tori, name in ((ip1_ip5, 'propagative IP1 -> IP5'), (turn, 'propagative, one turn'), (inv, 'invariant')):
    ax.semilogy(r, nonlinear(tori), 'o-', label=name)
ax.set(xlabel='r_x = r_y [sigma]', ylabel='largest nonlinear harmonic / linear', title='HL-LHC b1, octupoles off')
ax.legend()
fig.savefig('lhc.png', dpi=130)
