"""Propagative tori against exact spectra (results 3 and 9 of the NLBD WG study) and against plain tracking.

The lines: 4 cells, each a thin multipole (sextupole, octupole, decapole, dodecapole, k_n = 1) and a phase advance
(cos mu_x = 3/5, cos mu_y = 5/13). One passage of a circle is a polynomial of degree 120: its spectrum is known
exactly (data/result*_exact.npz, double-double). Run: python -m pytest tests (or python tests/test_propagative.py).
"""
from pathlib import Path
import numpy as np
import xtrack as xt
import xtori
import xtori.maps

# Unit coordinates with k_n = 1: the default step 0.1 of the linear matrix (4th-order difference, error ~ h^4)
# leaves W wrong by 4e-5 here, so these strongly nonlinear lines use a small step.
xtori.maps.LINEAR_STEP = 1e-3

DATA = Path(__file__).parent/'data'
MU = (np.arctan2(4, 3), np.arctan2(12, 5))


def multipole_line(betx=1., alfx=0., bety=1., alfy=0.):
    elements, names = [], []
    for j, n in enumerate((2, 3, 4, 5)):
        elements += [xt.Multipole(knl=[0]*n+[1.]),
                     xt.LineSegmentMap(qx=MU[0]/(2*np.pi), qy=MU[1]/(2*np.pi), betx=betx, alfx=alfx, bety=bety,
                                       alfy=alfy)]
        names += [f'multipole{n}', f'rotation{j+1}']
    line = xt.Line(elements=elements, element_names=names)
    line.particle_ref = xt.Particles(p0c=1e9)
    line.config.XTRACK_GLOBAL_XY_LIMIT = None             # the default aperture drops |x| > 1 m silently
    return line


def exact(name):
    d = np.load(DATA/f'{name}_exact.npz')
    return d['m'], d['hi'], d['lo']


def test_result3_one_plane():
    """The circle x - i px = 1.2 e^{i theta}, y at rest, after one passage: sum |c - c_exact| at round-off."""
    line = multipole_line()
    tori = xtori.propagative(line, J=[[1.2**2/2, 0]], n_frequencies=121, nemitt=None)
    m, hi, lo = exact('result3')
    c = np.zeros(len(m), complex)
    B = tori.band[0]
    c[m.max()-B:m.max()+B+1] = tori.c[0, 0, :, 0]
    error = np.sum(np.abs((c-hi)-lo))
    print(f'result 3: sum |c - exact| = {error:.1e}')
    assert error < 1e-12


def test_result9_two_planes():
    """The 2-torus with r = (1/2, 2/5) after one passage: sum over both planes at round-off."""
    line = multipole_line()
    tori = xtori.propagative(line, J=[[.5**2/2, .4**2/2]], n_frequencies=121, nemitt=None)
    m, hi, lo = exact('result9')
    assert tori.band[0] == tori.band[1] == m.max()
    error = np.sum(np.abs((tori.c[0]-hi)-lo))
    print(f'result 9: sum |c - exact| = {error:.1e}')
    assert error < 1e-12


def test_points_and_segments():
    """A line with beta != 1 and alpha != 0: the torus at theta = 0 is the tracked point, for one full turn and for
    segments (also through the end of the line); the linear harmonic turns by the phase advance."""
    line = multipole_line(betx=2.5, alfx=-.4, bety=.7, alfy=.2)
    point = np.array([[.3, .05, -.2, .1], [.1, -.2, 0., 0.]])
    for start, end, cells in ((None, None, 4), ('multipole3', 'multipole5', 2), ('multipole4', 'multipole3', 3)):
        tori = xtori.propagative(line, points=point, start=start, end=end, n_frequencies=81, nemitt=None)
        p = line.build_particles(x=point[:, 0], px=point[:, 1], y=point[:, 2], py=point[:, 3])
        if start is None:
            line.track(p)
        elif line.element_names.index(end) > line.element_names.index(start):
            line.track(p, ele_start=start, ele_stop=end)
        else:                                               # through the end of the line
            line.track(p, ele_start=start)
            line.track(p, ele_stop=end)
        tracked = np.stack([p.x, p.px, p.y, p.py], axis=1)
        miss = np.abs(tori.physical(0., 0.)[:, :, ...].T-tracked).max()
        mu = np.array(MU)*cells/(2*np.pi) % 1
        print(f'{start} -> {end}: point missed by {miss:.1e}, phase advance {tori.mu} vs {mu}')
        assert miss < 1e-13
        assert np.allclose(tori.mu, mu, atol=1e-13)


if __name__ == '__main__':
    test_result3_one_plane()
    test_result9_two_planes()
    test_points_and_segments()
