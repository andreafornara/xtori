"""Invariant tori of Hénon maps, checked by tracking: M(K(theta)) = K(theta + 2 pi Q) on random angles, and the
tori through points pass through them. Run: python -m pytest tests (or python tests/test_invariant.py)."""
import sys
import tempfile
import numpy as np
import xtrack as xt
import xtori


def henon_line(Qx=.2071, Qy=.28):
    """One turn: the thin sextupole px += x^2 - y^2, py -= 2 x y, then a rotation by (Qx, Qy)."""
    R = np.eye(6)
    for i, q in ((0, Qx), (2, Qy)):
        c, s = np.cos(2*np.pi*q), np.sin(2*np.pi*q)
        R[i:i+2, i:i+2] = [[c, s], [-s, c]]
    line = xt.Line(elements=[xt.Multipole(knl=[0, 0, -2]), xt.FirstOrderTaylorMap(m1=R)], element_names=['kick', 'rot'])
    line.particle_ref = xt.Particles(p0c=450e9)
    return line


def invariance(line, tori, n=64):
    """Largest |M(K(theta)) - K(theta + 2 pi Q)| over n random angles, per torus (physical units)."""
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2*np.pi, size=(2, n))
    Q = np.nan_to_num(tori.Q)                          # a plane at rest: no angle
    start = tori.physical(*theta)                       # (4, tori, n)
    p = line.build_particles(x=start[0].ravel(), px=start[1].ravel(), y=start[2].ravel(), py=start[3].ravel())
    line.track(p, freeze_longitudinal=True)
    image = np.stack([p.x, p.px, p.y, p.py]).reshape(start.shape)
    order = np.argsort(p.particle_id)
    image = np.stack([v[order] for v in (p.x, p.px, p.y, p.py)]).reshape(start.shape)
    shifted = np.stack([tori.physical(theta[0]+2*np.pi*q[0], theta[1]+2*np.pi*q[1])[:, i] for i, q in enumerate(Q)],
                       axis=1)
    return np.abs(image-shifted).max(axis=(0, 2))


def rays(degrees, n, radius=.12):
    """Actions of n tori per ray, up to the radius."""
    angle = np.radians(degrees)
    r = radius*np.arange(1, n+1)/n
    J = ((r[None, :, None]*np.stack([np.cos(angle), np.sin(angle)], 1)[:, None])**2/2).reshape(-1, 2)
    J[J < 1e-20] = 0
    return J


def test_henon_4d():
    """3 rays from the x axis to the y axis, 5 tori each, r <= 0.12 per plane."""
    line = henon_line()
    tori = xtori.invariant(line, J=rays([0, 45, 90], 5), n_frequencies=41, nemitt=None, tolerance=1e-13)
    error = invariance(line, tori)
    print(f'Hénon 4D: {tori.converged.sum()}/{len(tori)} converged, invariance {error.max():.1e}')
    assert tori.converged.all() and tori.error.max() <= 1e-13
    assert error.max() < 1e-12


def test_tolerance_points():
    """One tolerance for the tori of given actions and through points (x, px, y, py), K(0) = point: every converged
    torus is below it on 1.5 times the angles and passes through its point, at loose and tight tolerances."""
    line = henon_line()
    the_map = xtori.build_map(line, nemitt=None)
    points = np.array([[.05, .02, .03, -.01], [.1, 0, 0, 0], [0, 0, .08, .01], [.12, .03, .1, 0]])
    for tolerance in (1e-6, 1e-9, 1e-13):
        tori = xtori.invariant(the_map, points=points, n_frequencies=41, tolerance=tolerance)
        miss = np.abs(tori.physical(0., 0.).T-points).max()
        check = xtori.validate(the_map, tori)
        print(f'points, tolerance {tolerance:g}: {tori.converged.sum()}/{len(tori)} converged, miss {miss:.1e}, '
              f'error {tori.error.max():.1e}, on 1.5 times the angles {check.max():.1e}')
        assert tori.converged.all()
        assert tori.error.max() <= tolerance and tori.miss.max() <= tolerance and miss <= tolerance
        assert check.max() < 2*tolerance
        # the torus found, solved again from its actions: the same tunes
        again = xtori.invariant(the_map, J=tori.J, n_frequencies=41, tolerance=tolerance)
        assert np.abs(np.nan_to_num(again.Q-tori.Q)).max() < 100*tolerance
    assert invariance(line, tori).max() < 1e-12


def test_larger_band():
    """Too few harmonics: the tori go to a larger band, from actions and through points; their spectra keep their own
    band, in memory and in a file."""
    the_map = xtori.build_map(henon_line(), nemitt=None)
    tori = xtori.invariant(the_map, J=rays([30, 60], 5, .2), n_frequencies=11, tolerance=1e-8)
    assert tori.converged.all() and len(tori.blocks) > 1 and len(np.unique(tori.angles)) > 1
    assert xtori.validate(the_map, tori).max() < 1e-7
    theta = np.linspace(0, 6, 7)
    whole = xtori.InvariantTori(**{**tori.__dict__, 'blocks': [(np.arange(len(tori)), tori.c)]})
    assert np.abs(whole.normalized(theta, 2*theta)-tori.normalized(theta, 2*theta)).max() < 1e-15
    assert np.array_equal(tori.cm(1, 0), whole.cm(1, 0))
    with tempfile.TemporaryDirectory() as folder:
        tori.save(folder+'/tori.npz')
        loaded = xtori.load(folder+'/tori.npz')
    assert np.array_equal(loaded.c, tori.c) and np.array_equal(loaded.spectrum(9), tori.spectrum(9))
    through = xtori.invariant(the_map, points=tori.physical(1., 2.).T, n_frequencies=11, tolerance=1e-8)
    print(f'larger band: angles {tori.angles}, through points {through.angles}')
    assert through.converged.all()
    assert np.abs(through.J-tori.J).max() < 1e-7 and np.abs(through.Q-tori.Q).max() < 1e-6


def test_parts():
    """The same tori in one part and in several."""
    module = sys.modules['xtori.invariant']
    the_map = xtori.build_map(henon_line(), nemitt=None)
    J = rays(np.linspace(5, 85, 6), 5)
    one = xtori.invariant(the_map, J=J, n_frequencies=21, tolerance=1e-10)
    fit, log = module.grid_points_that_fit, []
    module.grid_points_that_fit = lambda xp: 5*8*31**2              # room for 8 tori, each with 4 neighbours
    try:
        several = xtori.invariant(the_map, J=J, n_frequencies=21, tolerance=1e-10, log=log.append)
    finally:
        module.grid_points_that_fit = fit
    print(f'30 tori in 4 parts, difference of the tunes {np.abs(one.Q-several.Q).max():.1e}')
    assert any('4 parts' in line for line in log) and one.converged.all() and several.converged.all()
    assert np.abs(one.Q-several.Q).max() < 1e-8


if __name__ == '__main__':
    test_henon_4d()
    test_tolerance_points()
    test_larger_band()
    test_parts()
