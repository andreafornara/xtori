"""The resonance lines that drive invariant tori (xtori.invariant), from their spectra only (no map call).

    res = resonances(tori, order=14)
    failing = lines_of_failures(tori, res['lines'])

A line n_x Q_x + n_y Q_y = p drives the harmonics e_x + n and e_x - n of x, e_y + n and e_y - n of y: the closer a
torus is to the line, the larger they are. The figure of both: plots.resonance_map.
"""
from math import gcd
import numpy as np
from matplotlib.tri import LinearTriInterpolator, TriAnalyzer, Triangulation
from scipy.stats import fisher_exact
from .fourier import band_of

# lines_of_failures. The distances are in units of the largest amplitude of the tori.
NEAR = .008                     # a torus is on a line below this distance ...
BESIDE = .025                   # ... and beside it between NEAR and this one
LEVEL = .01                     # probability to find a line by chance, over all the lines


def resonances(tori, order=14):
    """The lines of order |n_x| + |n_y| <= order that cross the tune footprint, and on every torus:
        lines     (L, 3) the lines (n_x, n_y, p)
        power     (tori, L) log10 P: the largest of the harmonics (1, 0) +- n of x and (0, 1) +- n of y, relative
                  to the linear harmonic of the plane (-inf: these harmonics are 0, as on a torus with a plane at rest)
        share     (tori, L) P over the largest nonlinear harmonic of the torus: 1 when the line drives it"""
    Q = tori['Q']                                       # (tori, 2) the tunes of the invariant tori

    def size(mx, my, plane):                            # |c_m| of x (plane 0) or y (1); 0 beyond the band of the torus
        return np.abs(tori.cm(mx, my)[:, plane])

    # The lines. n.Q = p crosses the footprint when p lies between the smallest and the largest n.Q of its tunes.
    footprint = Q[tori['converged'] & off_the_axes(tori)]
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
    P = np.zeros((len(Q), len(lines)))
    with np.errstate(divide='ignore', invalid='ignore'):
        for i, (nx, ny, p) in enumerate(lines):
            x = np.maximum(size(1+nx, ny, 0), size(1-nx, -ny, 0))/linear_x
            y = np.maximum(size(nx, 1+ny, 1), size(-nx, 1-ny, 1))/linear_y
            P[:, i] = np.fmax(x, y)                     # fmax: a plane at rest (0 / 0 = NaN) is left out

        # The largest nonlinear harmonic: all but (1, 0) of x and (0, 1) of y.
        largest = np.zeros(len(Q))
        for g, c in tori.parts():
            Bx, By = band_of(c)
            mx, my = np.arange(-Bx, Bx+1)[:, None], np.arange(-By, By+1)
            x = np.where((mx == 1) & (my == 0), 0, np.abs(c[:, 0])).max(axis=(1, 2))/linear_x[g]
            y = np.where((mx == 0) & (my == 1), 0, np.abs(c[:, 1])).max(axis=(1, 2))/linear_y[g]
            largest[g] = np.fmax(x, y)
        share = np.nan_to_num(P/largest[:, None])       # a circle (0 / 0): no line drives it
        power = np.log10(P)

    return dict(lines=np.array(lines, int).reshape(-1, 3), power=power, share=share)


def between_tori(tori):
    """The triangles between the converged tori with two angles, in the plane of the amplitudes (r_x, r_y), to
    interpolate their tunes. Returns these tori and the triangles, without the long flat ones along the border."""
    good = np.flatnonzero(tori['converged'] & off_the_axes(tori))
    assert np.linalg.matrix_rank(tori.r[good]-tori.r[good].mean(axis=0), tol=1e-6*tori.r.max()) == 2, \
        'the tori must cover an area of the (r_x, r_y) plane, not one line'
    triangles = Triangulation(*tori.r[good].T)
    triangles.set_mask(TriAnalyzer(triangles).get_flat_tri_mask(.02))
    return good, triangles


def off_the_axes(tori):
    """On a torus with a plane (almost) at rest, the tune of this plane is not on the footprint."""
    return tori.r.min(axis=1) > .005*tori.r.max(axis=1)


def lines_of_failures(tori, lines):
    """The numbers k of the lines[k] on which the failed tori concentrate, the most significant first: more of them on
    the line than beside it (Fisher's exact test). The tori on a line found are left out of the search for the next one.

    The tunes of a failed torus are not known: they are interpolated between the converged tori."""
    failed = ~tori['converged']
    if not failed.any():
        return []
    good, triangles = between_tori(tori)
    Qx, Qy = [LinearTriInterpolator(triangles, tori['Q'][good, plane]) for plane in (0, 1)]

    # The distance of every torus from line n, |n.Q - p| / |d(n.Q)/dr|, over the largest amplitude.
    Q = np.stack([f(*tori.r.T).filled(np.nan) for f in (Qx, Qy)])                              # NaN: not in a triangle
    dQ = np.stack([[d.filled(np.nan) for d in f.gradient(*tori.r.T)] for f in (Qx, Qy)])       # (plane, d/dr, tori)
    distance = []
    for nx, ny, p in lines:
        slope = np.linalg.norm(nx*dQ[0]+ny*dQ[1], axis=0)
        distance.append(np.abs(nx*Q[0]+ny*Q[1]-p)/slope/tori.r.max())

    left = off_the_axes(tori) & np.isfinite(Q[0])
    found = []
    while True:
        chance = []                             # the probability of so many failures on the line, if it has no effect
        for d in distance:
            on, beside = left & (d < NEAR), left & (d >= NEAR) & (d < BESIDE)
            table = [[np.sum(on & failed), np.sum(on & ~failed)], [np.sum(beside & failed), np.sum(beside & ~failed)]]
            chance.append(fisher_exact(table, alternative='greater')[1])
        if not chance or min(chance) > LEVEL/len(lines):
            return found
        k = int(np.argmin(chance))
        found.append(k)
        left = left & (distance[k] >= NEAR)
