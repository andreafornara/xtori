"""Invariant tori of Hénon maps, checked by tracking: M(K(theta)) = K(theta + 2 pi Q) on random angles, and the
tori through points pass through them. Run: python -m pytest tests (or python tests/test_invariant.py)."""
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


def test_henon_4d():
    """3 rays from the x axis to the y axis, 5 tori each, r <= 0.12 per plane."""
    line = henon_line()
    angle = np.radians([0, 45, 90])
    r = .12*np.arange(1, 6)/5
    J = ((r[None, :, None]*np.stack([np.cos(angle), np.sin(angle)], 1)[:, None])**2/2).reshape(-1, 2)
    J[J < 1e-20] = 0
    tori = xtori.invariant(line, J=J, n_frequencies=41, nemitt=None, um_limit=1e-6)
    error = invariance(line, tori)
    print(f'Hénon 4D: {tori.converged.sum()}/{len(tori)} converged, invariance {error.max():.1e}')
    assert tori.converged.all()
    assert error.max() < 1e-12


def test_henon_points():
    """Tori through points (x, px, y, py): K(0) = point."""
    line = henon_line()
    points = np.array([[.05, .02, .03, -.01], [.1, 0, 0, 0], [0, 0, .08, .01]])
    tori = xtori.invariant(line, points=points, n_frequencies=41, nemitt=None, um_limit=1e-6)
    miss = np.abs(tori.physical(0., 0.).T-points).max()
    error = invariance(line, tori)
    print(f'Hénon points: {tori.converged.sum()}/{len(tori)} converged, miss {miss:.1e}, invariance {error.max():.1e}')
    assert tori.converged.all()
    assert miss < 1e-10
    assert error.max() < 1e-12


if __name__ == '__main__':
    test_henon_4d()
    test_henon_points()
