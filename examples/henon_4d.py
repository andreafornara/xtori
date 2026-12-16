# %% 4D Hénon map: propagative and invariant tori at the same actions. Run cell by cell, or as a script.
import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt
import xtori

# %% Settings
CONTEXT = None                      # None: CPU; xtori.gpu_context(1) for GPU 1
J = np.array([[.12**2/2, .08**2/2]])  # actions (unit coordinates: r = sqrt(2 J) = 0.12, 0.08)

# %% The line: one turn is the kick px += x^2 - y^2, py -= 2 x y (thin sextupole) and a rotation by Q = (0.2071, 0.28)
R = np.eye(6)
for i, q in ((0, .2071), (2, .28)):
    c, s = np.cos(2*np.pi*q), np.sin(2*np.pi*q)
    R[i:i+2, i:i+2] = [[c, s], [-s, c]]
line = xt.Line(elements=[xt.Multipole(knl=[0, 0, -2]), xt.FirstOrderTaylorMap(m1=R)], element_names=['kick', 'rot'])
line.particle_ref = xt.Particles(p0c=450e9)

# %% Propagative: the circle at these actions after one turn (immediate). Invariant: the torus at these actions
prop = xtori.propagative(line, J=J, n_frequencies=41, nemitt=None, context=CONTEXT)
inv = xtori.invariant(line, J=J, n_frequencies=41, nemitt=None, tolerance=1e-12, context=CONTEXT)

# %% Plot: the tori in (x, px) at theta_y = 0, and the spectra of x - i px along m_x (m_y = 0)
theta = np.linspace(0, 2*np.pi, 400)
fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
circle = np.sqrt(2*J[0, 0])*np.exp(1j*theta)
ax[0].plot(circle.real, -circle.imag, color='0.6', label='circle (start)')
for tori, name in ((prop, 'propagative (one turn)'), (inv, f'invariant, Q = {inv.Q[0, 0]:.5f}, {inv.Q[0, 1]:.5f}')):
    x, px = tori.normalized(theta, 0.)[:2, 0]
    ax[0].plot(x, px, label=name)
ax[0].set(aspect='equal', xlabel='x', ylabel='px', title='tori at theta_y = 0')
ax[0].legend(fontsize=8)
for tori, name in ((prop, 'propagative'), (inv, 'invariant')):
    ax[1].semilogy(tori.mx, np.abs(tori.cx[0, :, tori.band[1]]), 'o-', ms=3, label=name)   # c_m^(x), m_y = 0
ax[1].set(xlabel='m_x (m_y = 0)', ylabel='|c| of x - i px', title='spectra')
ax[1].legend()
fig.savefig('henon_4d.png', dpi=130)
