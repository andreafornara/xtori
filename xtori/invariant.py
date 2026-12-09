"""Invariant tori of the one-turn map of an Xsuite line, every torus on its own, and their spectra.

    tori = invariant(line, J=J)                          # at the start of the line
    tori = invariant(line, points=xy, at='ip1')          # through physical points (x, px, y, py) at ip1

The one-turn map from `at` in normalized coordinates (maps.py). Every torus starts from the circle of the linear map
at its actions (through its point) and is solved by the Newton of solve.py (newton_step.py, fourier.py), all tori of
a group in one batch. The groups:
    two_angles  J_x > 0 and J_y > 0, on N x N angles
    x_axis      J_y = 0: one angle, y at rest, on N angles
    y_axis      J_x = 0: one angle, solved as an x_axis torus of the map with the planes x and y exchanged
Its spectrum is c[a, B_x + m_x, B_y + m_y] of z_a = x_a - i px_a, |m| <= B = n_frequencies // 2; the grid has
N = 3 B + 1 angles per plane (harmonics beyond B are cut at every step). A torus is converged when a Newton step moves
it by less than `um_limit` micrometres (sqrt(dx^2 + dy^2), largest over the angles). The tori not converged start once
more from the nearest converged torus (retry); a torus that still does not converge keeps its last torus and stays
converged = False. The twist (how the tunes change with the actions) comes from the nearest tori (nearest_pairs) at no
extra cost; a torus without two neighbours in independent directions takes it from the map (a few more map calls).
Any number of tori: each group is solved in batches that fit in the free memory, each batch a sector of neighbouring
tori.

The resonances that drive the tori: resonances.py.
"""
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from . import solve
from .maps import load
from .fourier import coefficients, shift, action, spectra
from .newton_step import set_actions_and_origins, origins
from .propagative import physical_to_normalized, at_rest
from .tori import InvariantTori

RESONANCE = 1e-5                # harmonics with |1 - e^{2 pi i m.Q}| below this are not corrected (tracked lattice)
RESONANCE_ROUNDOFF = 1e-3       # the same for a map exact to double precision (the Henon lines): with 1e-8 the tori
                                # near high-order lines (4D) do not converge; 1e-3 leaves their resonant harmonics
                                # less accurate (relative power up to 1e-11)
STEPS = 60                      # most Newton steps
BYTES = 600                     # memory per torus and per point of its grid of angles (measured about 370 on LHC)


def free_memory(xp):
    """Free memory [bytes] for the tori: of the GPU, or of the host within the memory limit of the process."""
    if xp is not np:
        return xp.cuda.Device().mem_info[0]
    free = os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    try:                                                # a cgroup memory limit (systemd-run -p MemoryMax=...)
        group = open('/proc/self/cgroup').read().strip().split(':')[-1]
        path = f'/sys/fs/cgroup{group}'
        limit = open(f'{path}/memory.max').read().strip()
        if limit != 'max':
            free = min(free, int(limit)-int(open(f'{path}/memory.current').read()))
    except (OSError, ValueError):
        pass
    return free


def invariant(line, J=None, points=None, at=None, n_frequencies=31, context=None, nemitt=2.5e-6, um_limit=.5,
              log=print):
    """The invariant tori of an xt.Line (see the top of this file), an InvariantTori (tori.py).

    J: (tori, 2) actions [sigma^2/2]; or points: (tori, 4) or (tori, 2) physical (x, px, y, py) at `at`, the tori
    through them (K(0) = point; tori.J holds the actions found). One torus: J = [[Jx, Jy]].
    at: element name, index or s [m] (None: the start of the line).
    n_frequencies: odd, harmonics |m_a| <= n_frequencies // 2. context: an Xsuite context (None: CPU).
    nemitt: normalized emittance [m] of the sigmas (None: scale 1; um_limit then counts the unit as metres).
    um_limit: a torus is converged when a Newton step moves it by less than this [um]."""
    assert (J is None) != (points is None), 'give J or points'
    assert n_frequencies % 2 == 1, 'n_frequencies must be odd'
    the_map = load(line, at, None, context, nemitt, log)
    info = the_map.info
    ray, point, physical = None, None, None
    if points is None:
        J = np.atleast_2d(np.asarray(J, float))
        phi = np.round(np.degrees(np.arctan2(np.sqrt(J[:, 1]), np.sqrt(J[:, 0]))), 6)
        _, ray, count = np.unique(phi, return_inverse=True, return_counts=True)
        ray = np.where(count[ray] > 1, ray, -1)                             # a ray: two tori or more
    else:
        physical = np.atleast_2d(np.asarray(points, float))
        physical = np.pad(physical, ((0, 0), (0, 4-physical.shape[1])))
        point = physical_to_normalized(physical, info['co_start'], np.array(info['W_start']), info['scale'])
        J = at_rest(np.stack([point[:, 0]**2+point[:, 1]**2, point[:, 2]**2+point[:, 3]**2], axis=1)/2)
        point[:, :2][J[:, 0] == 0], point[:, 2:][J[:, 1] == 0] = 0, 0
        ray = np.full(len(J), -1)
    result = solved(the_map, np.sqrt(2*J), ray, n_frequencies//2, um_limit, log, point)
    return InvariantTori(J=result['J'], Q=result['Q'], c=result['c'], band=result['band'], angles=result['angles'],
                         converged=result['converged'], residual=result['residual'],
                         last_step_um=result['last_step_um'], steps=result['steps'], point=physical,
                         co=np.array(info['co_start']), W=np.array(info['W_start']), scale=info['scale'],
                         at=info['start'], nemitt=info['nemitt'], limit_um=um_limit, noise=the_map.noise,
                         tunes=the_map.tunes, seconds=result['seconds'], map_points=result['map_points'])


def solved(the_map, r, ray, B, limit, log, point=None):
    """The tori of amplitudes r (tori, 2), group by group (two_angles, x_axis, y_axis), harmonics up to B, as a dict.
    point (tori, 4): the tori through these normalized points (r: the first guess)."""
    J = r*r/2
    band = [B if np.any(r[:, a] > 0) else 0 for a in range(2)]          # no angle in a plane: only m = 0
    result = dict(J=J, r=r, ray=ray, phi=np.degrees(np.arctan2(r[:, 1], r[:, 0])), Q=np.full((len(J), 2), np.nan),
                  c=np.zeros((len(J), 2, 2*band[0]+1, 2*band[1]+1), complex), residual=np.full(len(J), np.inf),
                  converged=np.zeros(len(J), bool), last_step_um=np.full(len(J), np.nan), steps=np.zeros(len(J), int),
                  band=np.array(band), angles=3*B+1)
    solve.use(the_map.xp)
    clock = time.perf_counter()
    groups = dict(two_angles=np.flatnonzero((J[:, 0] > 0) & (J[:, 1] > 0)),
                  x_axis=np.flatnonzero((J[:, 0] > 0) & (J[:, 1] == 0)),
                  y_axis=np.flatnonzero((J[:, 0] == 0) & (J[:, 1] > 0)))
    # Batches that fit in the free memory, each a sector of neighbouring tori (by angle, then amplitude)
    free = free_memory(the_map.xp)
    points = 0
    for name, g in groups.items():
        if len(g) == 0:
            continue
        per_torus = BYTES*(3*B+1)**(2 if name == 'two_angles' else 1)
        batches = int(np.ceil(len(g)*per_torus/(.9*free)))
        if batches > 1:
            log(f'{name}: {len(g)} tori in {batches} batches ({free/1e9:.1f} GB free)')
        g = g[np.lexsort((np.hypot(r[g, 0], r[g, 1]), result['phi'][g]))]
        for part in np.array_split(g, batches):
            points += solve_group(the_map, result, name, part, B, limit, log, point)
    if point is not None:
        points += off_axis(the_map, result, point, B, limit, log)
    result['seconds'] = time.perf_counter()-clock
    result['map_points'] = points
    log(f'{len(J)} tori ({result["converged"].sum()} converged) on {3*B+1} angles per plane in '
        f'{result["seconds"]:.0f} s, {points/1e6:.1f} M map points')
    return result


def off_axis(the_map, result, point, B, limit, log):
    """Points on an axis missed by more than limit [um] by their torus with one angle, whose plane at rest is driven
    (Henon 4D on the y axis: px += -y^2). They lie on a torus with two angles: solved again as such, from the torus with
    one angle plus, in its plane at rest, the circle through the point. Returns the number of map points used."""
    z0 = result['c'].sum(axis=(2, 3))                                   # z(0) of every torus
    miss = point-np.stack([z0[:, 0].real, -z0[:, 0].imag, z0[:, 1].real, -z0[:, 1].imag], axis=1)
    xy = 1e6*the_map.info['scale']*np.array(the_map.info['W_start'])[[0, 2]]
    miss_um = np.hypot(*(xy@miss.T))
    axis = (result['J'][:, 0] == 0) | (result['J'][:, 1] == 0)
    redo = np.flatnonzero(axis & result['converged'] & (miss_um > limit))
    if not len(redo):
        return 0
    b = result['band']                                                  # room for the harmonics of both planes
    result['c'] = np.pad(result['c'], ((0, 0), (0, 0), (B-b[0], B-b[0]), (B-b[1], B-b[1])))
    result['band'] = np.array([B, B])
    rest = np.where(result['J'][redo, 1] == 0, 1, 0)                    # the plane at rest of each torus
    c = result['c'][redo].copy()
    zmiss = miss[redo, 2*rest]-1j*miss[redo, 2*rest+1]
    c[rest == 1, 1, B, B+1] += zmiss[rest == 1]
    c[rest == 0, 0, B+1, B] += zmiss[rest == 0]
    Q = result['Q'][redo].copy()
    Q[np.isnan(Q)] = np.array(the_map.tunes)[rest]
    result['J'][redo, rest] = np.abs(zmiss)**2/2
    points = solve_group(the_map, result, 'two_angles', redo, B, limit, log, point, start=(c, Q), alone=True)
    log(f'{len(redo)} points on an axis missed by their torus with one angle (up to {miss_um[redo].max():.2g} um): '
        f'again with two angles, {result["converged"][redo].sum()} converged')
    return points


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


def swap(K):
    """The planes x and y exchanged: coordinates (y, py, x, px)."""
    return K[:, [2, 3, 0, 1]]


def solve_group(the_map, result, name, g, B, limit, log, point=None, start=None, alone=False):
    """Solve the tori g of one group (two_angles, x_axis or y_axis), retry the ones not converged, and fill the result.
    point: the tori through these points (all tori). start: spectra and tunes (c, Q) of the tori g to start from
    (None: circles). alone: the twist from the map, not from the nearest tori. Returns the number of map points used."""
    cp = solve.np
    N = 3*B+1                                                   # angles per plane
    J = result['J'][g]
    P = None if point is None else cp.asarray(point[g][:, [2, 3, 0, 1]] if name == 'y_axis' else point[g])
    if name == 'y_axis':                                        # an x axis torus of the swapped map
        J = np.ascontiguousarray(J[:, ::-1])
    W = np.array(the_map.info['W_start'])
    xy = cp.asarray(1e6*the_map.info['scale']*W[[0, 2]])       # (x, y) [um] of the normalized coordinates
    tracked = [0]                                               # map points used

    def one_turn(K):
        """M(K), K (tori, 4, Nx, Ny)."""
        tracked[0] += K.shape[0]*K.shape[-2]*K.shape[-1]
        if name == 'y_axis':
            x, px, y, py = swap(K).transpose(1, 0, 2, 3)
            return swap(cp.stack(the_map.one_turn(x, px, y, py), axis=1))
        return cp.stack(the_map.one_turn(K[:, 0], K[:, 1], K[:, 2], K[:, 3]), axis=1)

    def micrometres(dK):
        """The largest sqrt(dx^2 + dy^2) [um] over the angles, per torus."""
        if name == 'y_axis':
            dK = swap(dK)
        d = cp.tensordot(xy, dK, axes=([1], [1]))               # (2, tori, Nx, Ny)
        return cp.max(cp.hypot(d[0], d[1]).reshape(len(dK), -1), axis=1)

    # start: the circles and their tunes; with one angle the y plane at rest keeps its linear tune. Every torus has
    # its angle origins at zero; a point is at the angles phi0 of its torus (on a circle: the phases of x - i px and
    # y - i py)
    Ny = N if name == 'two_angles' else 1
    phi0 = None
    if start is None:
        K0 = solve.circle(cp.asarray(J), N, Ny)
        if P is not None:
            phi0 = cp.angle(P[:, [0, 2]]-1j*P[:, [1, 3]])
        Q0 = solve.circle_tunes(one_turn, K0)
        if Ny == 1:
            Q0[:, 1] = the_map.tunes[0] if name == 'y_axis' else the_map.tunes[1]
    else:                                                       # the given spectra on the N x Ny grid
        c, Q0 = start
        m = np.arange(-B, B+1) % N
        F = np.zeros((len(c), 2, N, Ny), complex)
        F[:, :, m[:, None], m[None, :]] = c
        z = np.fft.ifft2(F)*N*Ny
        K0 = cp.asarray(np.stack([z[:, 0].real, -z[:, 0].imag, z[:, 1].real, -z[:, 1].imag], axis=1))
        Q0 = cp.asarray(Q0)
        if P is not None:                                       # the point at angle 0: origins to zero
            phi0 = origins(K0)
            K0 = set_actions_and_origins(K0, cp.asarray(J))
    local = nearest_pairs(np.sqrt(2*J), across=name == 'two_angles')
    local = None if alone or np.all(local < 0) else cp.asarray(local)      # None: the twist from the map
    resonance = RESONANCE_ROUNDOFF if the_map.noise < 1e-14 else RESONANCE

    def run(start, phi, J, E=None, frozen=None):
        return solve.solve(one_turn, cp.asarray(J), N, B, local, micrometres, limit, resonance=resonance,
                           steps=STEPS, start=start, E=E, frozen=frozen, point=P, phi=phi)

    K, Q, E, converged, last, steps, phi = run((K0, Q0), phi0, J)

    # retry: the tori not converged once more, from the nearest converged torus (actions set again); the converged
    # ones frozen, neighbours for the twist
    ok = solve.to_host(converged)
    failed = np.flatnonzero(~ok)
    if len(failed) and ok.any():
        good = np.flatnonzero(ok)
        r = np.sqrt(2*J)
        nearest = good[np.argmin(np.linalg.norm(r[good][None]-r[failed][:, None], axis=2), axis=1)]
        f, n = cp.asarray(failed), cp.asarray(nearest)
        K0, Q0, J0, phi0 = K.copy(), Q.copy(), J.copy(), None if P is None else phi.copy()
        Q0[f] = Q[n]
        if P is None:
            K0[f] = set_actions_and_origins(K[n], cp.asarray(J[failed]))
        else:                                                   # the nearest torus as it is, with its actions; the
            K0[f] = K[n]                                        # point at its grid point nearest to the point
            J0[failed] = solve.to_host(action(K[n]))
            distance = cp.sum((K[n]-P[f][:, :, None, None])**2, axis=1).reshape(len(failed), -1)
            i, j = cp.unravel_index(cp.argmin(distance, axis=1), K.shape[-2:])
            phi0[f] = 2*np.pi*cp.stack([i/K.shape[-2], j/K.shape[-1]], axis=1)
        K2, Q2, E2, converged2, last2, steps2, phi2 = run((K0, Q0), phi0, J0, E, cp.asarray(ok))
        K[f], Q[f], E[f], converged[f], last[f], steps[f] = K2[f], Q2[f], E2[f], converged2[f], last2[f], steps2[f]
        if P is not None:
            phi[f] = phi2[f]
        log(f'{name}: {len(failed)} tori not converged, again from the nearest converged torus: '
            f'{int(solve.to_host(converged2)[failed].sum())} converged')

    # the result, in the planes of the map; through points: the angles moved so that K(0) = point
    if P is not None:
        K = shift(K, phi/(2*np.pi))
    if name == 'y_axis':
        K = swap(K).transpose(0, 1, 3, 2)                       # the angle back to theta_y
        Q = Q[:, ::-1].copy()
        Q[:, 0] = cp.nan
    elif name == 'x_axis':
        Q[:, 1] = cp.nan
    if P is not None:                                           # the actions of the tori found
        result['J'][g] = solve.to_host(action(K))
    residual = solve.to_host(cp.abs(E).reshape(len(E), -1).max(axis=1))
    residual[~np.isfinite(residual)] = np.inf
    Q, c = solve.to_host(Q), spectra(K, result['band'])
    # Safety: tunes outside [-1, 2] are not tunes (a diverged Newton). Such a torus gets NaN tunes and spectrum: huge
    # numbers there would spoil whatever uses the spectra.
    angle = ~np.isnan(Q)                                        # the planes with an angle (NaN: plane at rest)
    garbage = np.any(angle & ~((Q > -1) & (Q < 2)), axis=1) | ~np.all(np.isfinite(c), axis=(1, 2, 3))
    Q[garbage], c[garbage], residual[garbage] = np.nan, np.nan, np.inf
    result['Q'][g] = Q
    result['c'][g] = c
    result['residual'][g] = residual
    result['converged'][g] = solve.to_host(converged)
    result['last_step_um'][g] = solve.to_host(last)
    result['steps'][g] = solve.to_host(steps)
    return tracked[0]
