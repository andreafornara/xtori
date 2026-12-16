"""The two results of xtori: PropagativeTori and InvariantTori. Both hold, for every torus on its own,

    T(theta) = (x - i px, y - i py) = sum_m c_m e^{i m.theta},  c_m = (c_m^(x), c_m^(y)),  |m_a| <= B_a = band[a]
    in the normalized coordinates where the tori are, with

    cx, cy (tori, 2Bx+1, 2By+1)              the matrices c_m^(x), c_m^(y): harmonic m at [:, Bx + m_x, By + m_y]
    mx, my                                   the harmonic numbers along those two axes (-B..B)
    cm(m_x, m_y) (tori, 2)                   the vector c_m of one harmonic
    power()                                  |c_m^(x)|^2, |c_m^(y)|^2 over the linear power (the 2D spectra plotted
                                             in the tori studies)
    c (tori, 2, 2Bx+1, 2By+1)                cx and cy stacked (the stored array)
    J (tori, 2)                              actions [sigma^2 / 2: r = sqrt(2 J) is the amplitude in sigmas]
    co, W, scale                             physical = co + scale W (x, px, y, py)

and evaluate the tori at any angles (normalized or physical coordinates). Arrays are numpy; save / load as .npz.
"""
import json
from functools import cached_property
import numpy as np
from .fourier import band_of, resize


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

    @property
    def cx(self):
        """c_m^(x), the spectrum of x - i px: (tori, 2Bx+1, 2By+1), harmonic m at [:, Bx + m_x, By + m_y]."""
        return self.c[:, 0]

    @property
    def cy(self):
        """c_m^(y), the spectrum of y - i py: (tori, 2Bx+1, 2By+1), harmonic m at [:, Bx + m_x, By + m_y]."""
        return self.c[:, 1]

    @property
    def mx(self):
        """m_x along the second axis of cx, cy."""
        return np.arange(-self.band[0], self.band[0]+1)

    @property
    def my(self):
        """m_y along the third axis of cx, cy."""
        return np.arange(-self.band[1], self.band[1]+1)

    def cm(self, m_x, m_y):
        """c_m = (c_m^(x), c_m^(y)) of the harmonic m = (m_x, m_y): (tori, 2); zero outside the band."""
        out = np.zeros((len(self), 2), complex)
        for tori, c in self.parts():
            Bx, By = band_of(c)
            if abs(m_x) <= Bx and abs(m_y) <= By:
                out[tori] = c[:, :, Bx+m_x, By+m_y]
        return out

    def parts(self):
        """The spectra as [(tori, c), ...], each c on its own band."""
        return [(np.arange(len(self)), self.c)]

    def power(self):
        """The 2D spectra of the tori studies (spectra_2d.html): |c_m^(x)|^2 and |c_m^(y)|^2 over the linear power
        sum |c_m|^2 of both planes for |m_x|, |m_y| <= 1. Two arrays (tori, 2Bx+1, 2By+1), axes mx, my."""
        Bx, By = self.band
        linear = np.sum(np.abs(self.c[:, :, Bx-1:Bx+2, By-1:By+2])**2, axis=(1, 2, 3))
        p = np.abs(self.c)**2/linear[:, None, None, None]
        return p[:, 0], p[:, 1]

    def normalized(self, theta_x, theta_y=0.):
        """(x, px, y, py) normalized, each of the shape (tori,) + broadcast(theta_x, theta_y)."""
        theta_x, theta_y = np.broadcast_arrays(np.asarray(theta_x, float), np.asarray(theta_y, float))
        z = np.zeros((len(self), 2)+theta_x.shape, complex)                # (tori, plane, ...)
        for tori, c in self.parts():
            Bx, By = band_of(c)
            ex = np.exp(1j*np.multiply.outer(theta_x, np.arange(-Bx, Bx+1)))      # (..., 2Bx+1)
            ey = np.exp(1j*np.multiply.outer(theta_y, np.arange(-By, By+1)))
            z[tori] = np.einsum('tpab,...a,...b->tp...', c, ex, ey)
        return np.stack([z[:, 0].real, -z[:, 0].imag, z[:, 1].real, -z[:, 1].imag])

    def physical(self, theta_x, theta_y=0.):
        """(x, px, y, py) in metres and radians, at the place of the tori."""
        u = self.normalized(theta_x, theta_y)
        return np.asarray(self.co).reshape((4,)+(1,)*(u.ndim-1))+self.scale*np.tensordot(self.W, u, axes=1)

    def save(self, path, kind=None):
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        other = {k: v for k, v in self.__dict__.items() if not isinstance(v, np.ndarray)}
        np.savez(path, kind=kind or self.kind, other=json.dumps(other, default=float), **arrays)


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
        error        ||e||_inf, the largest harmonic |e_m| of the error M(K(theta)) - K(theta + 2 pi Q)
        converged    error <= tolerance (for tori through points: also miss)
        diagnosis    converged, not converged or lost (particles lost or Newton diverged)
        point, miss  the points (physical, at `at`) the tori pass through at theta = 0, and the distance of K(0) from
                     them [sigma]
        angles       angles per plane of the grid of each torus, 3 B + 1
        r            (tori, 2) the amplitudes sqrt(2 J)

    The tori solved on a larger band keep it: blocks = [(tori, c), ...], one block per band. spectrum(k) is the
    spectrum of torus k on its own band; c (cx, cy) puts all of them on the largest band, made when first used (with
    many tori and one large band that is a lot of memory)."""
    kind = 'invariant'

    @property
    def r(self):
        """The amplitudes sqrt(2 J): (tori, 2). The actions of a torus through a point are only known when it is
        converged; the others take the amplitudes of their point (those of the circle through it)."""
        r = np.sqrt(2*np.maximum(self.J, 0))
        if self.point is not None:
            x, px, y, py = np.linalg.solve(self.W, (self.point-self.co).T/self.scale)
            circle = np.stack([np.hypot(x, px), np.hypot(y, py)], axis=1)
            r = np.where(self.converged[:, None], r, circle)
        return r

    @cached_property
    def band(self):
        return np.max([band_of(c) for _, c in self.blocks], axis=0)

    @cached_property
    def c(self):
        Bx, By = self.band
        c = np.zeros((len(self), 2, 2*Bx+1, 2*By+1), complex)
        for tori, part in self.blocks:
            c[tori] = resize(part, Bx, By)
        return c

    def spectrum(self, k):
        """c (2, 2Bx+1, 2By+1) of torus k on its own band."""
        for tori, part in self.blocks:
            if k in tori:
                return part[np.flatnonzero(tori == k)[0]]

    def parts(self):
        return self.blocks

    def save(self, path):
        fields = {k: v for k, v in self.__dict__.items() if k not in ('blocks', 'c', 'band')}
        for i, (tori, part) in enumerate(self.blocks):
            fields[f'block{i}_tori'], fields[f'block{i}_c'] = tori, part
        Tori(**fields).save(path, self.kind)


def load(path):
    """A PropagativeTori or InvariantTori saved with .save(path)."""
    d = np.load(path, allow_pickle=False)
    fields = json.loads(str(d['other']))
    fields.update({k: d[k] for k in d.files if k not in ('kind', 'other')})
    blocks = []
    while f'block{len(blocks)}_c' in fields:
        blocks.append((fields.pop(f'block{len(blocks)}_tori'), fields.pop(f'block{len(blocks)}_c')))
    if blocks:
        fields['blocks'] = blocks
    return {'propagative': PropagativeTori, 'invariant': InvariantTori}.get(str(d['kind']), Tori)(**fields)
