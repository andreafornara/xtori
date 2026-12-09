"""The two results of xtori: PropagativeTori and InvariantTori. Both hold, for every torus on its own,

    c[torus, plane, B_x + m_x, B_y + m_y]    Fourier coefficients of z_x = x - i px and z_y = y - i py in the
                                             normalized coordinates where the tori are:
                                             z(theta) = sum_m c[m] e^{i m.theta},  |m_a| <= B_a = band[a]
    J (tori, 2)                              actions [sigma^2 / 2: r = sqrt(2 J) is the amplitude in sigmas]
    co, W, scale                             physical = co + scale W (x, px, y, py)

and evaluate the tori at any angles (normalized or physical coordinates). Arrays are numpy; save / load as .npz.
"""
import json
import numpy as np


class Tori:
    kind = 'tori'

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __getitem__(self, name):                # tori['c'] as well as tori.c
        return getattr(self, name)

    def __len__(self):
        return len(self.J)

    def __repr__(self):
        return f'{type(self).__name__}: {len(self)} tori, band {tuple(int(b) for b in self.band)}'

    def normalized(self, theta_x, theta_y=0.):
        """(x, px, y, py) normalized, each of the shape (tori,) + broadcast(theta_x, theta_y)."""
        theta_x, theta_y = np.broadcast_arrays(np.asarray(theta_x, float), np.asarray(theta_y, float))
        Bx, By = self.band
        mx, my = np.arange(-Bx, Bx+1), np.arange(-By, By+1)
        ex = np.exp(1j*np.multiply.outer(theta_x, mx))                     # (..., 2Bx+1)
        ey = np.exp(1j*np.multiply.outer(theta_y, my))
        z = np.einsum('tpab,...a,...b->tp...', self.c, ex, ey)            # (tori, plane, ...)
        return np.stack([z[:, 0].real, -z[:, 0].imag, z[:, 1].real, -z[:, 1].imag])

    def physical(self, theta_x, theta_y=0.):
        """(x, px, y, py) in metres and radians, at the place of the tori."""
        u = self.normalized(theta_x, theta_y)
        return np.asarray(self.co).reshape((4,)+(1,)*(u.ndim-1))+self.scale*np.tensordot(self.W, u, axes=1)

    def save(self, path):
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        other = {k: v for k, v in self.__dict__.items() if not isinstance(v, np.ndarray)}
        np.savez(path, kind=self.kind, other=json.dumps(other, default=float), **arrays)


class PropagativeTori(Tori):
    """Circles at `start`, after one passage to `end` (one full turn if end = start). In normalized coordinates at
    end, the linear part of the passage is a rotation by mu (2 pi mu_a per plane): the linear harmonics are
    c[x, (1, 0)] = sqrt(2 Jx) e^{2 pi i mu_x + i phi_x}, c[y, (0, 1)] the same in y; every other harmonic is the
    nonlinear content of the passage at these actions.

        J, point     the actions of the circles, and the points (physical, at start) they pass through at theta = 0
        phase        (tori, 2) the angles phi of those points on the circles
        mu           (2,) phase advance start -> end [2 pi]
        tail         (tori,) largest harmonic on the edge of the band, relative to the largest one (aliasing check)
        co, W        at end; co_start, W_start at start
    """
    kind = 'propagative'


class InvariantTori(Tori):
    """Invariant tori of the one-turn map at `at`: M(K(theta)) = K(theta + 2 pi Q).

        J            the actions of the tori (for tori through points: the actions found)
        Q            (tori, 2) tunes (NaN for a plane at rest)
        converged    the last Newton step moved the torus by less than limit_um
        residual     the largest invariance error over the angles (normalized units)
        point        the points (physical, at `at`) the tori pass through at theta = 0
    """
    kind = 'invariant'


def load(path):
    """A PropagativeTori or InvariantTori saved with .save(path)."""
    d = np.load(path, allow_pickle=False)
    fields = json.loads(str(d['other']))
    fields.update({k: d[k] for k in d.files if k not in ('kind', 'other')})
    return {'propagative': PropagativeTori, 'invariant': InvariantTori}.get(str(d['kind']), Tori)(**fields)
