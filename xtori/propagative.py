"""Propagative tori: circles of the linear normal form at `start`, after one passage of the line to `end`.

    tori = propagative(line, J=J)                                  # one full turn from the start of the line
    tori = propagative(line, J=J, start='ip1', end='ip5')          # element names, indices or s [m]
    tori = propagative(line, points=xy, start='ip1', end='ip5')    # circles through physical points at start

One tracking pass of the circles and one FFT: no Newton, no map call beyond the passage. The result holds the
spectrum of each torus at end (tori.py, PropagativeTori): its linear harmonics are the rotation by the phase
advance, the other harmonics the nonlinear content of the passage at that action.
"""
import time
import numpy as np
from . import maps, solve
from .fourier import spectra
from .tori import PropagativeTori


def physical_to_normalized(point, co, W, scale):
    """Physical points (n, 4) -> normalized (n, 4)."""
    return (np.linalg.inv(W)@(np.asarray(point, float)-np.asarray(co)).T).T/scale


def at_rest(J):
    """J with the actions below 1e-20 of the total set to 0: a plane at rest (round-off of W and of the closed orbit
    gives a point on an axis a tiny action in the other plane)."""
    J = np.array(J, float)
    J[J < 1e-20*J.sum(axis=1, keepdims=True)] = 0
    return J


def circles(J, phase, Nx, Ny, xp):
    """Circles z_a = sqrt(2 J_a) e^{i (theta_a + phase_a)} on an Nx x Ny grid: (tori, 4, Nx, Ny)."""
    tx, ty = xp.meshgrid(2*np.pi*xp.arange(Nx)/Nx, 2*np.pi*xp.arange(Ny)/Ny, indexing='ij')
    r, phase = xp.asarray(np.sqrt(2*J))[:, :, None, None], xp.asarray(phase)[:, :, None, None]
    zx, zy = r[:, 0]*xp.exp(1j*(tx+phase[:, 0])), r[:, 1]*xp.exp(1j*(ty+phase[:, 1]))
    return xp.stack([zx.real, -zx.imag, zy.real, -zy.imag], axis=1)


def propagative(line, J=None, points=None, start=None, end=None, n_frequencies=31, context=None, nemitt=2.5e-6,
                log=print):
    """The propagative tori of an xt.Line, or of its map (maps.build_map: start, end, context and nemitt are then set
    there), see the top of this file.

    J: (tori, 2) actions [sigma^2/2] of the circles at start; or points: (tori, 4) or (tori, 2) physical
    (x, px, y, py) at start, the circles through them (their phase at theta = 0).
    start, end: where the circles start and where the tori are observed (end None: one full turn from start).
    n_frequencies: odd, harmonics |m_a| <= n_frequencies // 2 kept; the grid has 3 B + 1 angles per plane.
    context: an Xsuite context (None: CPU). nemitt: normalized emittance [m] of the sigmas (None: scale 1)."""
    assert (J is None) != (points is None), 'give J or points'
    assert n_frequencies % 2 == 1, 'n_frequencies must be odd'
    the_map = maps.as_map(line, start, end, context, nemitt, log)
    xp, info = the_map.xp, the_map.info
    solve.use(xp)
    clock = time.perf_counter()
    if points is None:
        J = np.atleast_2d(np.asarray(J, float))
        phase, point = np.zeros_like(J), None
    else:
        point = np.atleast_2d(np.asarray(points, float))
        point = np.pad(point, ((0, 0), (0, 4-point.shape[1])))
        U = physical_to_normalized(point, info['co_start'], np.array(info['W_start']), info['scale'])
        z = U[:, [0, 2]]-1j*U[:, [1, 3]]
        J, phase = at_rest(np.abs(z)**2/2), np.angle(z)

    # One group per number of angles: both planes, x only, y only
    B = n_frequencies//2
    N = 3*B+1
    band = np.array([B if np.any(J[:, a] > 0) else 0 for a in range(2)])
    c = np.zeros((len(J), 2, 2*band[0]+1, 2*band[1]+1), complex)
    for g, (Nx, Ny) in ((np.flatnonzero((J[:, 0] > 0) & (J[:, 1] > 0)), (N, N)),
                        (np.flatnonzero((J[:, 0] > 0) & (J[:, 1] == 0)), (N, 1)),
                        (np.flatnonzero((J[:, 0] == 0) & (J[:, 1] > 0)), (1, N)),
                        (np.flatnonzero((J[:, 0] == 0) & (J[:, 1] == 0)), (1, 1))):
        if len(g):
            K = circles(J[g], phase[g], Nx, Ny, xp)
            image = xp.stack(the_map.passage(K[:, 0], K[:, 1], K[:, 2], K[:, 3]), axis=1)
            c[g] = spectra(image, band)

    # Aliasing check: the largest harmonic on the edge of the band, relative to the largest harmonic
    a = np.abs(c)
    edge = np.zeros(a.shape[2:], bool)
    if band[0]:
        edge[[0, -1], :] = True
    if band[1]:
        edge[:, [0, -1]] = True
    with np.errstate(invalid='ignore', divide='ignore'):
        tail = a[:, :, edge].max(axis=(1, 2))/a.max(axis=(1, 2, 3)) if edge.any() else np.zeros(len(J))
    lost = ~np.all(np.isfinite(c), axis=(1, 2, 3))
    seconds = time.perf_counter()-clock
    log(f'{len(J)} propagative tori {info["start"]} -> {info["end"]} on {N} angles per plane in {seconds:.2f} s'
        + (f', {lost.sum()} with lost particles' if lost.any() else ''))
    return PropagativeTori(J=J, phase=phase, point=point, c=c, band=band, angles=N, mu=the_map.mu,
                           tail=tail, lost=lost, co=np.array(info['co_end']), W=np.array(info['W_end']),
                           co_start=np.array(info['co_start']), W_start=np.array(info['W_start']),
                           scale=info['scale'], start=info['start'], end=info['end'], nemitt=info['nemitt'],
                           noise=the_map.noise, tunes=the_map.tunes, seconds=seconds)
