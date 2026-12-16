"""Invariant tori of the one-turn map of an Xsuite line, every torus on its own, and their spectra.

    tori = invariant(line, J=J)                          # at the start of the line
    tori = invariant(line, points=xy, at='ip1')          # through physical points (x, px, y, py) at ip1
    m = build_map(line, 'ip1')                           # the tracker once (slow on a large line), for any number of
    tori = invariant(m, J=J)                             # calls

The one-turn map from `at` in normalized coordinates (maps.py). The tori are solved by the Newton of solve.py
(newton_step.py, fourier.py) in three groups:
    two angles  J_x > 0 and J_y > 0, on N x N angles
    x axis      J_y = 0: one angle, y at rest, on N angles
    y axis      J_x = 0: one angle, solved as x axis tori of the map with the planes x and y exchanged
Its spectrum is c[a, B_x + m_x, B_y + m_y] of z_a = x_a - i px_a, |m| <= B = n_frequencies // 2; the grid has
N = 3 B + 1 angles per plane (GRID; harmonics beyond B are cut at every step).

A torus is converged when ||e||_inf, the largest harmonic |e_m| of its error E = M(K(theta)) - K(theta + 2 pi Q), is
at most `tolerance` (a pure number: the coordinates are normalized); a torus through a point must also pass within
`tolerance` of it. Every group goes through the same steps (solve_group):
    1. all tori, from their start (circle_start, one_angle_start)
    2. the lost tori (particles lost or Newton diverged) once more, from the nearest converged torus (from_nearest)
    3. the tori not converged (their error does not go down any more) on twice the band, while that helps
The twist (how the tunes change with the actions) comes from the nearest tori (nearest_pairs) at no extra cost; a
torus without two neighbours in independent directions takes it from the map (a few more map calls). Any number of
tori: they are solved in parts that fit in the free memory, each a sector of neighbouring tori.

The resonances that drive the tori: resonances.py.
"""
import os
import time
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from . import solve
from .fourier import action, spectra, on_grid, band_of, resize, to_host
from .maps import as_map
from .newton_step import set_actions_and_origins
from .propagative import physical_to_normalized, at_rest
from .solve import NOT_CONVERGED, CONVERGED, LOST
from .tori import InvariantTori

RESONANCE = 1e-5                # harmonics with |1 - e^{2 pi i m.Q}| below this are not corrected (tracked lattice)
RESONANCE_ROUNDOFF = 1e-3       # the same for a map exact to double precision (the Henon lines): with 1e-8 the tori
                                # near high-order lines (4D) do not converge; 1e-3 leaves their resonant harmonics
                                # less accurate (relative power up to 1e-11)
STEPS = 60                      # most Newton steps
GRID = 3                        # N = GRID B + 1 angles per plane: with 3, the quadratic part of the map (harmonics up
                                # to 2B) folds only beyond the band (2/3 rule)
DOUBLINGS = 3                   # not converged: the band doubled at most this many times
BYTES = 600                     # memory per grid point of the tori solved together, where they are solved
HOST_BYTES = 250                # the same on the host, for tori solved on the GPU (their copies)


# ------------------------------ memory ------------------------------------------------------------------------------

def free_memory(xp):
    """Free memory [bytes]: of the GPU, or of the host within the memory limit of the process."""
    if xp is not np:
        return xp.cuda.Device().mem_info[0]+xp.get_default_memory_pool().free_bytes()
    free = os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    try:                                                # a cgroup memory limit (systemd-run -p MemoryMax=...)
        group = open('/proc/self/cgroup').read().strip().split(':')[-1]
        path = f'/sys/fs/cgroup{group}'
        limit = open(f'{path}/memory.max').read().strip()
        if limit != 'max':
            stat = dict(line.split() for line in open(f'{path}/memory.stat'))
            files = int(stat['inactive_file'])+int(stat['active_file'])         # cached files: given back when needed
            free = min(free, int(limit)-int(open(f'{path}/memory.current').read())+files)
    except (OSError, ValueError, KeyError):
        pass
    return free


def grid_points_that_fit(xp):
    """How many grid points (tori x angles) can be solved together in the free memory: of the GPU and of the host."""
    if xp is np:
        return .9*free_memory(np)/BYTES
    return min(.9*free_memory(xp)/BYTES, .9*free_memory(np)/HOST_BYTES)


# ------------------------------ the tori ----------------------------------------------------------------------------

def invariant(line, J=None, points=None, at=None, n_frequencies=31, context=None, nemitt=2.5e-6, tolerance=1e-6,
              log=print):
    """The invariant tori of an xt.Line, or of its map (maps.build_map: at, context and nemitt are those given there),
    see the top of this file. Returns an InvariantTori (tori.py).

    J: (tori, 2) actions [sigma^2/2]; or points: (tori, 4) or (tori, 2) physical (x, px, y, py) at `at`, the tori
    through them (K(0) = point; tori.J holds the actions found). One torus: J = [[Jx, Jy]].
    at: element name, index or s [m] (None: the start of the line).
    n_frequencies: odd, harmonics |m_a| <= n_frequencies // 2 (more for the tori that need it).
    context: an Xsuite context (None: CPU).
    nemitt: normalized emittance [m] of the sigmas (None: scale 1, the tolerance is then in the units of the line).
    tolerance: a torus is converged when the largest harmonic of its invariance error, and its distance to the point,
    are at most this."""
    assert (J is None) != (points is None), 'give J or points'
    assert n_frequencies % 2 == 1, 'n_frequencies must be odd'
    the_map = as_map(line, at, None, context, nemitt, log)
    info = the_map.info
    point, physical = None, None
    if points is None:
        J = np.atleast_2d(np.asarray(J, float))
    else:                                                               # first guess: the circles through the points
        physical = np.atleast_2d(np.asarray(points, float))
        physical = np.pad(physical, ((0, 0), (0, 4-physical.shape[1])))
        point = physical_to_normalized(physical, info['co_start'], np.array(info['W_start']), info['scale'])
        J = at_rest(np.stack([point[:, 0]**2+point[:, 1]**2, point[:, 2]**2+point[:, 3]**2], axis=1)/2)
        point[:, :2][J[:, 0] == 0], point[:, 2:][J[:, 1] == 0] = 0, 0

    solve.use(the_map.xp)
    one_turn = OneTurn(the_map)
    clock = time.perf_counter()
    tori = solve_tori(one_turn, J, n_frequencies//2, tolerance, log, point)
    seconds = time.perf_counter()-clock
    converged = tori.status == CONVERGED
    log(f'{len(J)} tori ({converged.sum()} converged) in {seconds:.0f} s, {one_turn.points/1e6:.1f} M map points')
    return InvariantTori(J=tori.J, Q=tori.Q, blocks=blocks(tori.c), converged=converged,
                         diagnosis=np.array(['not converged', 'converged', 'lost'])[tori.status],
                         error=tori.error, miss=tori.miss, steps=tori.steps,
                         angles=np.array([GRID*max(band_of(c))+1 for c in tori.c]),
                         tolerance=tolerance, point=physical, seconds=seconds, map_points=one_turn.points,
                         co=np.array(info['co_start']), W=np.array(info['W_start']), scale=info['scale'],
                         at=info['start'], nemitt=info['nemitt'], noise=the_map.noise, tunes=the_map.tunes)


def blocks(c):
    """The spectra c (list of (2, 2Bx+1, 2By+1)) as [(tori, c), ...], one array per band."""
    shapes = [a.shape for a in c]
    groups = [np.array([k for k, shape in enumerate(shapes) if shape == one]) for one in sorted(set(shapes))]
    return [(tori, np.stack([c[k] for k in tori])) for tori in groups]


class OneTurn:
    """The one-turn map of whole tori: one_turn(K) = M(K), K (tori, 4, Nx, Ny). exchanged: of the map with the planes x
    and y exchanged. points: the number of map points so far."""

    def __init__(self, the_map, exchanged=False):
        self.map, self.exchanged, self.points = the_map, exchanged, 0
        self.tunes = np.array(the_map.tunes)[::-1] if exchanged else np.array(the_map.tunes)

    def __call__(self, K):
        self.points += K.shape[0]*K.shape[2]*K.shape[3]
        if self.exchanged:
            K = exchange(K)
        image = solve.np.stack(self.map.one_turn(K[:, 0], K[:, 1], K[:, 2], K[:, 3]), axis=1)
        return exchange(image) if self.exchanged else image


def exchange(K):
    """The planes x and y exchanged: coordinates (y, py, x, px)."""
    return K[:, [2, 3, 0, 1]]


def solve_tori(one_turn, J, B, tolerance, log, point=None):
    """The tori of actions J (tori, 2), or through the normalized points (tori, 4) (J: the first guess), harmonics up to
    B, group by group. Returns their J, Q, c (list of spectra), error, miss, steps, status."""
    n = len(J)
    tori = SimpleNamespace(J=J.copy(), Q=np.full((n, 2), np.nan), c=[np.zeros((2, 1, 1), complex)]*n,
                           error=np.full(n, np.inf), miss=np.full(n, np.nan), steps=np.zeros(n, int),
                           status=np.full(n, LOST))

    x, y = J[:, 0] > 0, J[:, 1] > 0
    g = np.flatnonzero(x & y)                                           # two angles
    if len(g):
        if point is None:
            P, start = None, one_angle_start(one_turn, J[g], B, tolerance)
        else:
            P, start = point[g], circle_start(one_turn, J[g], B, point[g])
        put(tori, g, solve_group(one_turn, J[g], start, B, tolerance, log, P))
    g = np.flatnonzero(x & ~y)                                          # the x axis
    if len(g):
        P = None if point is None else point[g]
        start = circle_start(one_turn, J[g], B, P)
        put(tori, g, solve_group(one_turn, J[g], start, B, tolerance, log, P))
    g = np.flatnonzero(~x & y)                                          # the y axis: the x axis of the exchanged map
    if len(g):
        other = OneTurn(one_turn.map, exchanged=True)
        P = None if point is None else exchange(point[g])
        start = circle_start(other, J[g][:, ::-1], B, P)
        found = solve_group(other, J[g][:, ::-1], start, B, tolerance, log, P)
        found.J, found.Q = found.J[:, ::-1], found.Q[:, ::-1]
        found.c = [c[::-1].transpose(0, 2, 1) for c in found.c]
        put(tori, g, found)
        one_turn.points += other.points
    if point is not None:
        off_axis(one_turn, tori, point, B, tolerance, log)
    return tori


def put(tori, g, found):
    """The tori found (solve_group) are the tori g."""
    tori.J[g], tori.Q[g], tori.error[g] = found.J, found.Q, found.error
    tori.steps[g], tori.status[g] = found.steps, found.status
    for k, c in zip(g, found.c):
        tori.c[k] = c


def off_axis(one_turn, tori, point, B, tolerance, log):
    """The distance tori.miss of every torus from its point. Points on an axis missed by their torus with one angle,
    because its plane at rest is driven (Henon 4D on the y axis: px += -y^2), lie on a torus with two angles: solved
    again as such, from the torus with one angle plus, in the plane at rest, the circle through the point."""
    z = point[:, [0, 2]]-1j*point[:, [1, 3]]                            # x - i px and y - i py of the points

    def missed():                                                       # K(0) is the sum of the harmonics
        return z-np.array([c.sum(axis=(1, 2)) for c in tori.c])
    miss = missed()
    tori.miss = np.linalg.norm(miss, axis=1)
    one_angle = (tori.J[:, 0] == 0) != (tori.J[:, 1] == 0)
    g = np.flatnonzero(one_angle & (tori.status == CONVERGED) & (tori.miss > tolerance))
    if not len(g):
        return
    n = np.arange(len(g))
    rest = np.argmin(tori.J[g], axis=1)                                 # the plane at rest of each torus
    radius = miss[g, rest]                                              # of the circle, with its phase
    c = np.array([resize(tori.c[k], B, B) for k in g])
    c[n, rest, B+1-rest, B+rest] += radius                              # the harmonic (1, 0) of x or (0, 1) of y
    J = tori.J[g]
    J[n, rest] = np.abs(radius)**2/2
    Q = np.where(np.isnan(tori.Q[g]), one_turn.tunes, tori.Q[g])
    phi = np.angle(np.stack([c[:, 0, B+1, B], c[:, 1, B, B+1]], axis=1))    # the point is at angle 0 of c
    put(tori, g, solve_group(one_turn, J, (c, Q, phi), B, tolerance, log, point[g]))
    tori.miss = np.linalg.norm(missed(), axis=1)
    log(f'{len(g)} points on an axis not on a torus with one angle, again with two angles: '
        f'{(tori.status[g] == CONVERGED).sum()} converged')


# ------------------------------ the start of the tori: spectra c, tunes Q and the angles phi of the points -----------

def circle_spectra(J, B):
    """The spectra of the circles of actions J (tori, 2): the harmonics (1, 0) of x and (0, 1) of y."""
    c = np.zeros((len(J), 2, 2*B+1, 2*B+1), complex)
    c[:, 0, B+1, B], c[:, 1, B, B+1] = np.sqrt(2*J[:, 0]), np.sqrt(2*J[:, 1])
    return c


def circle_start(one_turn, J, B, point=None):
    """The circles and their tunes after one turn (a plane at rest: its linear tune). A point is at the phases of
    x - i px and y - i py."""
    one_angle = np.all(J[:, 1] == 0)
    c = circle_spectra(J, B)
    if one_angle:
        c = c[..., B:B+1]
    N = GRID*B+1
    Q = to_host(solve.circle_tunes(one_turn, on_grid(c, N, 1 if one_angle else N)))
    if one_angle:
        Q[:, 1] = one_turn.tunes[1]
    phi = None if point is None else np.angle(point[:, [0, 2]]-1j*point[:, [1, 3]])
    return c, Q, phi


def one_angle_start(one_turn, J, B, tolerance):
    """For tori with two angles: the torus with one angle of the larger plane (the smaller plane at rest, its driven
    response solved), plus the circle of the smaller plane. Where that torus is lost: the circles."""
    n = len(J)
    small = np.argmin(J, axis=1)                                        # the smaller plane of each torus
    J1 = J.copy()
    J1[np.arange(n), small] = 0
    one = solve_tori(one_turn, J1, B, tolerance, log=lambda *a: None)
    c = circle_spectra(J, B)
    for k in np.flatnonzero(one.status != LOST):
        c[k, 1-small[k]] = 0                                            # the larger plane: of the torus found
        c[k] += resize(one.c[k], B, B)
    Q = np.where(np.isnan(one.Q), one_turn.tunes, one.Q)                # the plane at rest: its linear tune
    return c, Q, None


# ------------------------------ one group of tori --------------------------------------------------------------------

def solve_group(one_turn, J, start, B, tolerance, log, point=None):
    """The tori of actions J (tori, 2), or through the points, all with two angles or all with one (y at rest), from
    start = (c, Q, phi), in the three steps at the top of this file."""
    c, Q, phi = start
    n = len(J)
    tori = SimpleNamespace(J=J.copy(), Q=Q, c=list(c), phi=phi, error=np.full(n, np.inf), miss=np.zeros(n),
                           steps=np.zeros(n, int), status=np.full(n, LOST))
    # 1. all tori
    newton(one_turn, tori, np.arange(n), B, tolerance, log, point)
    # 2. the lost ones, from the nearest converged torus
    lost = np.flatnonzero(tori.status == LOST)
    if len(lost) and np.any(tori.status == CONVERGED):
        from_nearest(tori, lost, J, B, point)
        newton(one_turn, tori, lost, B, tolerance, log, point)
        log(f'{len(lost)} tori lost, again from the nearest converged torus: '
            f'{(tori.status[lost] == CONVERGED).sum()} converged')
    # 3. the ones not converged, on twice the band, as long as their error goes down
    left = np.flatnonzero(tori.status == NOT_CONVERGED)
    for _ in range(DOUBLINGS):
        if not len(left):
            break
        B = 2*B
        better = newton(one_turn, tori, left, B, tolerance, log, point)
        log(f'{len(left)} tori not converged, again on {GRID*B+1} angles: '
            f'{(tori.status[left] == CONVERGED).sum()} converged')
        left = better[tori.status[better] == NOT_CONVERGED]

    # Tunes outside [-1, 2] are not tunes (a diverged Newton): no torus
    none = ~np.isfinite(tori.error) | np.any((tori.Q < -1) | (tori.Q > 2), axis=1)
    tori.Q[none], tori.error[none], tori.status[none] = np.nan, np.inf, LOST
    for k in np.flatnonzero(none):
        tori.c[k] = np.full_like(tori.c[k], np.nan)
    if np.all(J[:, 1] == 0):
        tori.Q[:, 1] = np.nan                                           # the plane at rest has no tune
    if point is not None:                                               # the angles moved so that K(0) = point
        for k in range(n):
            Bx, By = band_of(tori.c[k])
            m_phi = np.add.outer(np.arange(-Bx, Bx+1)*tori.phi[k, 0], np.arange(-By, By+1)*tori.phi[k, 1])
            tori.c[k] = tori.c[k]*np.exp(1j*m_phi)
    return tori


def newton(one_turn, tori, t, B, tolerance, log, point=None):
    """Newton on the tori t, from what they are now, harmonics up to B, in parts that fit in the memory. A new torus is
    kept if its error is lower. Returns the tori kept."""
    xp = solve.np
    one_angle = np.all(tori.J[:, 1] == 0)
    Nx, Ny = GRID*B+1, 1 if one_angle else GRID*B+1
    resonance = RESONANCE_ROUNDOFF if one_turn.map.noise < 1e-14 else RESONANCE
    r = amplitudes(tori.J)
    t = t[np.lexsort((np.hypot(r[t, 0], r[t, 1]), np.round(np.arctan2(r[t, 1], r[t, 0]), 8)))]   # by angle, then size
    parts = int(np.ceil(len(t)*5*Nx*Ny/max(1, grid_points_that_fit(xp))))      # 5: a torus and up to 4 neighbours
    parts = min(max(parts, 1), len(t))
    if parts > 1:
        log(f'{len(t)} tori on {Nx} angles in {parts} parts')
    kept = []
    for part in np.array_split(t, parts):
        # The part and, for its twist, the nearest converged tori (frozen)
        others = np.setdiff1d(np.flatnonzero(tori.status == CONVERGED), part)
        pool = np.concatenate([part, others])
        used = np.unique(nearest_pairs(r[pool], across=not one_angle)[:len(part)])
        pool = np.concatenate([part, pool[used[used >= len(part)]]])
        pairs = xp.asarray(nearest_pairs(r[pool], across=not one_angle))
        n = len(part)
        P, phi = None, None
        if point is not None:
            P, phi = xp.asarray(point[pool]), xp.asarray(tori.phi[pool])
        J = xp.asarray(tori.J[pool])
        K = set_actions_and_origins(on_grid([tori.c[k] for k in pool], Nx, Ny), J)
        K, Q, E, steps, phi, status = solve.solve(
            one_turn, K, xp.asarray(tori.Q[pool]), J, B, pairs, tolerance, resonance=resonance, steps=STEPS,
            frozen=xp.arange(len(pool)) >= n, point=P, phi=phi)

        error = to_host(solve.spectral_error(E[:n]))
        miss = np.zeros(n) if point is None else to_host(solve.distance(K[:n], phi[:n], P[:n]))
        better = np.flatnonzero(np.maximum(error, miss) < np.maximum(tori.error[part], tori.miss[part]))  # (not NaN)
        k = part[better]
        kept.append(k)
        if not len(k):                                                  # (cupy: no FFT of an empty batch)
            continue
        K = K[xp.asarray(better)]
        for torus, c in zip(k, spectra(K, (B, 0 if one_angle else B))):
            tori.c[torus] = c
        tori.Q[k], tori.status[k] = to_host(Q)[better], to_host(status)[better]
        tori.error[k], tori.miss[k] = error[better], miss[better]
        tori.steps[k] += to_host(steps)[better]
        if point is not None:                                           # the actions and the angles found
            tori.J[k], tori.phi[k] = to_host(action(K)), to_host(phi)[better]
    return np.concatenate(kept)


def from_nearest(tori, lost, J, B, point=None):
    """The lost tori replaced by the converged torus nearest to their actions J. Through points: with the actions of that
    torus, and the point at the angles of its nearest grid point."""
    good = np.flatnonzero(tori.status == CONVERGED)
    nearest = good[cKDTree(amplitudes(tori.J[good])).query(amplitudes(J[lost]))[1]]
    for k, near in zip(lost, nearest):
        tori.c[k] = tori.c[near]
    tori.Q[lost], tori.error[lost] = tori.Q[nearest], np.inf
    if point is None:
        return
    tori.J[lost] = tori.J[nearest]
    N = GRID*B+1
    K = to_host(on_grid([tori.c[k] for k in lost], N, 1 if np.all(J[:, 1] == 0) else N))
    away = np.sum((K-point[lost][:, :, None, None])**2, axis=1)
    i, j = np.unravel_index(np.argmin(away.reshape(len(lost), -1), axis=1), away.shape[1:])
    tori.phi[lost] = 2*np.pi*np.stack([i/away.shape[1], j/away.shape[2]], axis=1)


def amplitudes(J):
    """r = sqrt(2 J) (0 for a negative action, of a torus lost)."""
    return np.sqrt(2*np.maximum(J, 0))


def nearest_pairs(r, across=True, candidates=64):
    """The neighbours of the tori, from their amplitudes r (tori, 2), for the twist: pairs (tori, 2, 2),
    pairs[t, d] = (minus, plus) in two directions d. Direction 0: plus is the nearest other torus. Direction 1: the
    torus of smallest distance / |sin(angle to direction 0)|, at least 30 deg away. minus: the nearest torus on the
    opposite side (within 30 deg, at most 3 times farther), else t itself. Tori at the same r (the same torus) are not
    neighbours; of these, the first one stands for all. -1: no neighbour (or, across, all tori along one line), the
    twist from the map. across=False (tori with one angle, only the twist along direction 0 is used): direction 1 is
    the torus itself. The neighbours are searched among the `candidates` nearest amplitudes (k-d tree)."""
    n = len(r)
    pairs = np.full((n, 2, 2), -1)
    # the distinct amplitudes, in the order of their first torus (equal distances go to the lowest torus)
    _, first, same = np.unique(np.round(r/np.abs(r).max(), 9), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    first, same = first[order], np.argsort(order)[same.ravel()]        # same[t]: the amplitude of torus t
    R = r[first]
    m = len(R)
    if m < 2:
        return pairs
    a = np.arange(m)
    near = np.sort(cKDTree(R).query(R, k=min(m, candidates))[1], axis=1)   # (amplitudes, k), in index order
    D = R[near]-R[:, None]                                              # (amplitudes, k, 2)
    dist = np.hypot(D[..., 0], D[..., 1])
    dist[dist < 1e-9*np.abs(r).max()] = np.inf                          # itself (and the same, rounded apart)
    u = D/np.where(np.isfinite(dist), dist, 1)[..., None]               # unit directions

    def nearest(allowed):
        """Place (among the candidates) of the nearest allowed amplitude, and whether there is one."""
        d = np.where(allowed, dist, np.inf)
        k = np.argmin(d, axis=1)
        return k, np.isfinite(d[a, k])

    P = np.full((m, 2, 2), -2)                                          # -2: the torus itself
    plus0, found = nearest(True)
    cos0 = np.einsum('tnk,tk->tn', u, u[a, plus0])
    directions = [(0, plus0, cos0)]
    if across:
        sin = np.sqrt(np.maximum(1-cos0**2, 0))
        score = np.where(sin > .5, dist/np.maximum(sin, .5), np.inf)    # distance / |sin|: near, across direction 0
        plus1 = np.argmin(score, axis=1)
        found &= np.isfinite(score[a, plus1])
        directions.append((1, plus1, np.einsum('tnk,tk->tn', u, u[a, plus1])))
    for d, plus, cos in directions:
        minus, side = nearest((cos < -np.cos(np.radians(30))) & (dist < 3*dist[a, plus][:, None]))
        P[:, d, 1] = first[near[a, plus]]
        P[:, d, 0] = np.where(side, first[near[a, minus]], -2)
    P[~found] = -1
    pairs = P[same]                                                     # back to the tori
    itself = np.arange(n)[:, None, None]+0*pairs
    return np.where(pairs == -2, itself, pairs)


# ------------------------------ check -------------------------------------------------------------------------------

def validate(the_map, tori):
    """||e||_inf of the tori on 1.5 times their angles, so also the harmonics of the error that the grid of the solve
    folds back: a check independent of the solve. the_map: build_map, where the tori are."""
    solve.use(the_map.xp)
    xp, one_turn = the_map.xp, OneTurn(the_map)
    error = np.full(len(tori), np.inf)
    for k, c in tori.parts():
        found = np.all(np.isfinite(c), axis=(1, 2, 3))                  # (NaN: no torus)
        k, c = k[found], c[found]
        Nx, Ny = [3*(GRID*b+1)//2 if b else 1 for b in band_of(c)]
        size = max(1, int(grid_points_that_fit(xp)/(Nx*Ny)))            # tori per part
        for i in range(0, len(k), size):
            part = k[i:i+size]
            Q = xp.asarray(np.nan_to_num(tori.Q[part]))                 # (a plane at rest has no angle)
            E = solve.error(one_turn, on_grid(c[i:i+size], Nx, Ny), Q)
            error[part] = to_host(solve.spectral_error(E))
    return np.where(np.isnan(error), np.inf, error)
