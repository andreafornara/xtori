"""The resonance lines that drive invariant tori (xtori.invariant), from their spectra only (no map call).

    res = resonances(tori, order=14)

A line n_x Q_x + n_y Q_y = p drives the harmonics e_x + n and e_x - n of x, e_y + n and e_y - n of y: the closer a
torus is to the line, the larger they are.
"""
from math import gcd
import numpy as np


def resonances(tori, order=14):
    """The lines of order |n_x| + |n_y| <= order that cross the tune footprint, and on every torus:
        lines     (L, 3) the lines (n_x, n_y, p)
        power     (tori, L) log10 P: the largest of the harmonics (1, 0) +- n of x and (0, 1) +- n of y, relative
                  to the linear harmonic of the plane (-inf: these harmonics are 0, as on a torus with a plane at rest)"""
    Q = tori['Q']                                       # (tori, 2) the tunes of the invariant tori

    def size(mx, my, plane):                            # |c_m| of x (plane 0) or y (1); 0 beyond the band of the torus
        return np.abs(tori.cm(mx, my)[:, plane])

    # The footprint: the tunes of the converged tori with two angles (a plane at rest has Q = NaN).
    good = tori['converged'] & np.all(np.isfinite(Q), axis=1)
    footprint = Q[good]

    # The lines. n.Q = p crosses the footprint when p lies between the smallest and the largest n.Q of its tunes.
    lines = []
    for nx in range(0, order+1):
        for ny in range(-order, order+1):
            if nx+abs(ny) > order or nx+abs(ny) == 0:
                continue
            if nx == 0 and ny < 0:
                continue                                # -n is the same line as n
            nQ = footprint@[nx, ny]
            for p in range(int(np.ceil(nQ.min())), int(np.floor(nQ.max()))+1):
                if gcd(gcd(nx, abs(ny)), abs(p)) == 1:  # 2Qx + 2Qy = 2 is the line Qx + Qy = 1
                    lines.append((nx, ny, p))

    # The power. Line n drives the harmonics (1 + nx, ny) and (1 - nx, -ny) of x, (nx, 1 + ny) and (-nx, 1 - ny) of y.
    linear_x = size(1, 0, 0)                            # the harmonic (1, 0) of x, on every torus
    linear_y = size(0, 1, 1)                            # the harmonic (0, 1) of y (0 on a plane at rest)
    power = np.zeros((len(Q), len(lines)))
    with np.errstate(divide='ignore', invalid='ignore'):
        for i, (nx, ny, p) in enumerate(lines):
            x = np.maximum(size(1+nx, ny, 0), size(1-nx, -ny, 0))/linear_x
            y = np.maximum(size(nx, 1+ny, 1), size(-nx, 1-ny, 1))/linear_y
            power[:, i] = np.log10(np.fmax(x, y))       # fmax: a plane at rest (0 / 0 = NaN) is left out

    return dict(lines=np.array(lines), power=power)
