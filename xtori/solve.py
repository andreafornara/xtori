"""Newton for the invariant tori of a 4D symplectic map M of (x, px, y, py), all tori at once.

K[torus, coordinate, i, j] is the point at theta = 2 pi (i / Nx, j / Ny), coordinate = x, px, y, py. A torus with
tunes Q is invariant when M(K(theta)) = K(theta + 2 pi Q). It is converged when its error ||e||_inf (spectral_error),
and for a torus through a point also the distance to the point, is at most the tolerance; it stops when this does not
halve in STALL steps. A torus with the y plane at rest has one angle: Ny = 1 (see newton_step.py).

All map calls are in this file. The step itself is in newton_step.py, the Fourier operations in fourier.py.

Arrays:
    use                           numpy or cupy
Start:
    circle, circle_tunes          circles and their tunes
The map:
    error                         E = M(K(theta)) - K(theta + 2 pi Q)
    map_twist                     the twist by finite differences of the map, for tori without neighbours
Pieces of the loop:
    newton_update                 one step (no map call, unless the twist comes from the map)
The loop:
    solve                         the Newton loop
"""
import numpy
from . import fourier
from . import newton_step
from .fourier import shift, coefficients
from .newton_step import frame, twist, neighbour_twist, step, set_actions_and_origins, aim
np = numpy                                  # numpy, or cupy after use
POINTS = 4_000_000                          # grid points per Newton update (GPU memory): more tori go in parts
STALL = 2                                   # a torus whose error has not halved in this many steps stops
NOT_CONVERGED, CONVERGED, LOST = 0, 1, 2    # status of a torus
STEP = 1e-4                                 # map_twist: the change of action, relative to Jx + Jy


# ------------------------------ arrays -------------------------------------------------------------------------------

def use(xp):
    """Run fourier.py, newton_step.py and this file with the array module xp (numpy or cupy)."""
    global np
    np = xp                                 # in this file
    fourier.np = xp                         # and in the other two
    newton_step.np = xp


# ------------------------------ start: circles and their tunes ------------------------------------------------------

def circle(J, Nx, Ny):
    """Circles of actions J (tori, 2) on an Nx x Ny grid: x - i px = sqrt(2 Jx) e^{i theta_x},
    y - i py = sqrt(2 Jy) e^{i theta_y}. Ny = 1 (one angle) for Jy = 0."""
    theta_x, theta_y = np.meshgrid(2*np.pi*np.arange(Nx)/Nx, 2*np.pi*np.arange(Ny)/Ny, indexing='ij')
    # One radius per torus, shape (tori,). reshape(-1, 1, 1) makes it (tori, 1, 1): -1 keeps the tori, the two 1s
    # are empty axes for the two angles. Then rx*cos(theta_x), with theta_x (Nx, Ny), repeats each radius over the
    # whole grid of angles and gives (tori, Nx, Ny).
    rx = np.sqrt(2*J[:, 0]).reshape(-1, 1, 1)
    ry = np.sqrt(2*J[:, 1]).reshape(-1, 1, 1)
    K = np.empty((len(J), 4, Nx, Ny))
    K[:, 0] = rx*np.cos(theta_x)                        # x
    K[:, 1] = -rx*np.sin(theta_x)                       # px
    K[:, 2] = ry*np.cos(theta_y)                        # y
    K[:, 3] = -ry*np.sin(theta_y)                       # py
    return K


def circle_tunes(one_turn, K):
    """Tunes (tori, 2) of the circles K: the phase advance of the linear harmonic of each plane, (1, 0) of x - i px
    and (0, 1) of y - i py, in one turn (the harmonics a plane drives in the other do not count). One map call.
    A plane at rest (r = 0) gets NaN."""
    cx, cy = coefficients(K)                                    # before the turn
    ax, ay = coefficients(one_turn(K))                          # after the turn (one map call)
    with numpy.errstate(divide='ignore', invalid='ignore'):     # numpy arrays: a plane at rest divides by 0
        Qx = np.angle(ax[:, 1, 0]/cx[:, 1, 0])/(2*np.pi) % 1
        Qy = np.angle(ay[:, 0, 1]/cy[:, 0, 1])/(2*np.pi) % 1 if K.shape[-1] > 1 else np.full(len(K), np.nan)
    return np.column_stack([Qx, Qy])


# ------------------------------ the map: error of a torus -----------------------------------------------------------

def error(one_turn, K, Q):
    """E = M(K(theta)) - K(theta + 2 pi Q). One map call."""
    return one_turn(K)-shift(K, Q)


def spectral_error(E):
    """||e||_inf per torus: the largest |e_m| over the harmonics m of E_x - i E_px and E_y - i E_py (absolute, in the
    normalized coordinates of the tori)."""
    if len(E) == 0:
        return np.zeros(0)
    ex, ey = coefficients(E)
    return np.maximum(np.abs(ex).reshape(len(E), -1).max(axis=1), np.abs(ey).reshape(len(E), -1).max(axis=1))


def distance(K, phi, point):
    """Distance of the tori K(phi) from the points (tori, 4), in normalized coordinates. With one angle only x, px count:
    the plane at rest is driven, it cannot be aimed."""
    miss = point-shift(K, phi/(2*np.pi))[:, :, 0, 0]
    if K.shape[-1] == 1:
        miss = miss[:, :2]
    return np.sqrt(np.sum(miss**2, axis=1))


def map_twist(one_turn, K, Q, J):
    """Twist T of the tori K from the map, by central differences, for tori without neighbours. In each direction d

        V_d = h N_d                                 changes the action J_d by h (omega(L_c, N_d) = 1 if c = d, else 0)
        W_d = (M(K + V_d) - M(K - V_d)) / 2         its image

    with h = STEP (Jx + Jy) for each torus. Two map calls per direction; one direction for a torus with one angle.
    See newton_step.twist."""
    _, [Nx, Ny] = frame(K)
    h = (STEP*np.sum(J, axis=1)).reshape(-1, 1, 1, 1)          # (tori, 1, 1, 1), multiplies N (tori, 4, Nx, Ny)
    Vx = h*Nx
    Wx = (one_turn(K+Vx)-one_turn(K-Vx))/2
    Vy = h*Ny
    if K.shape[-1] == 1:                                        # one angle: N_y = 0, nothing changes in y
        Wy = np.zeros_like(Vy)
    else:
        Wy = (one_turn(K+Vy)-one_turn(K-Vy))/2
    return twist(K, Q, [Vx, Vy], [Wx, Wy])


# ------------------------------ pieces of the loop ------------------------------------------------------------------

def newton_update(one_turn, K, Q, E, J, pairs, by_map, t, band, resonance, point=None, phi=None):
    """New tori k and tunes q of the tori t after one Newton step, with the actions J and the angle origins at zero.
    The twist comes from the neighbours (pairs), or from the map (map_twist, the only map calls here) for the tori
    where by_map is True.

    point, phi (tori, 4), (tori, 2): the tori through these points, at the angles phi. Then also returned, for the
    tori t (aim): the tori and tunes moved to the point (actions J + dJ, tunes by mean(T) dJ / (2 pi)), the new
    angles and dJ; None without points.

    K, Q, E are passed for all tori, since the twist needs the neighbours of t; M(K) is formed for these neighbours
    only. The tori t go in parts of at most POINTS grid points, to stay within the GPU memory."""
    need = pairs[t]                                             # M(K) = E + K(theta + 2 pi Q) of the neighbours
    need = np.unique(need[need >= 0])
    image = np.zeros_like(K)
    if len(need):                                               # (cupy: no FFT of an empty batch)
        image[need] = E[need]+shift(K[need], Q[need])
    k = np.empty((len(t),)+K.shape[1:])
    q = np.empty((len(t), 2))
    aimed = None if point is None else (np.empty_like(k), np.empty_like(q), np.empty_like(q), np.empty_like(q))
    size = max(1, POINTS//(K.shape[-2]*K.shape[-1]))            # tori per part
    for i in range(0, len(t), size):
        part, s = t[i:i+size], slice(i, i+size)
        alone = by_map[part]                                    # the twist from the map
        if alone.all():
            T = map_twist(one_turn, K[part], Q[part], J[part])
        else:
            T = neighbour_twist(K, image, Q, pairs, part)
            if alone.any():
                T[alone] = map_twist(one_turn, K[part[alone]], Q[part[alone]], J[part[alone]])
        dK, dQ = step(K[part], Q[part], E[part], T, band, resonance)
        k[s] = set_actions_and_origins(K[part]+dK, J[part])
        q[s] = Q[part]+dQ
        if point is not None:
            k_point, q_point, phi_new, dJ = aimed
            phi_new[s], dJ[s] = aim(k[s], phi[part], point[part])
            k_point[s] = set_actions_and_origins(k[s], J[part]+dJ[s])
            T_mean = np.mean(T, axis=(-2, -1))[..., 0]          # (tori, 2, 2), 2 pi dQ/dJ
            q_point[s] = q[s]+np.einsum('tab,tb->ta', T_mean, dJ[s])/(2*np.pi)
    return k, q, aimed


# ------------------------------ the loop ----------------------------------------------------------------------------

def solve(one_turn, K, Q, J, band, pairs, tolerance, resonance=1e-8, steps=60, frozen=None, point=None, phi=None):
    """Newton from the tori K (tori, 4, Nx, Ny) with tunes Q and actions J (both (tori, 2)), harmonics up to band; every
    torus keeps its actions, and its angle origins at zero (set_actions_and_origins).

    point, phi (tori, 4), (tori, 2): the tori through these points instead: K(phi) = point, phi the angles of the
    points on the tori (J, phi: first guesses). Every step moves phi and J to the point (aim).

    tolerance: a torus is converged when its error is at most this, checked before each step: ||e||_inf
    (spectral_error), and with points the largest of ||e||_inf and the distance to the point. Every new torus is
    tracked, so E is always the error of K. A torus whose error has not halved in STALL steps stops, not converged. A
    torus with NaN in its error (particles lost), or with an error larger than itself (diverged), stops before that
    step and is lost.

    pairs: neighbours used for the twist (-1: none, the twist from the map, map_twist). A step with the neighbour twist
    that does not lower the error of a torus is undone, and that torus goes on with the twist from the map.
    frozen: converged tori used only as neighbours: not changed, not tracked, their error taken as zero.

    Returns K, Q, E, steps taken, phi (None without points) and status: NOT_CONVERGED, CONVERGED or LOST."""
    K, Q, J = K.copy(), Q.copy(), J.copy()          # changed in place below
    phi = None if phi is None else phi.copy()
    n = len(J)
    active = np.ones(n, dtype=bool) if frozen is None else ~frozen    # tori still iterating
    E = np.zeros_like(K)
    E[active] = error(one_turn, K[active], Q[active])
    status = np.full(n, NOT_CONVERGED)
    taken = np.zeros(n, dtype=int)                  # number of steps
    by_map = pairs[:, 0, 1] < 0                     # twist from the map

    def measure(t):                                 # what the tolerance is compared with, for the tori t
        now = spectral_error(E[t])
        return now if point is None or not len(t) else np.maximum(now, distance(K[t], phi[t], point[t]))
    now = measure(np.arange(n))                     # of every torus, kept up to date
    best, since = now.copy(), np.zeros(n, dtype=int)    # the lowest so far, and the steps since it last halved

    for _ in range(steps):
        done = active & (now <= tolerance)
        active[done], status[done] = False, CONVERGED
        t = np.flatnonzero(active)                  # tori to update now
        if not len(t):
            break
        k, q, aimed = newton_update(one_turn, K, Q, E, J, pairs, by_map, t, band, resonance, point, phi)
        if point is not None:
            k, q, phi_t, dJ = aimed                 # with the move to the point
        e = error(one_turn, k, q)
        # Lost: NaN in the error (particles lost), or an error larger than the torus itself (Newton diverged; a map
        # without aperture, like Henon, loses no particle). NaN fails the comparison, so it counts as lost.
        largest_error = np.max(np.abs(e).reshape(len(e), -1), axis=1)
        largest_torus = np.max(np.abs(k).reshape(len(k), -1), axis=1)
        lost = ~(largest_error < largest_torus)
        # The neighbour twist was too poor if the error did not go down: undo the step, go on with the map twist.
        before = np.max(np.abs(E[t]).reshape(len(t), -1), axis=1)
        retry = ~by_map[t] & ~(largest_error < before)
        by_map[t[retry]] = True
        stop = t[lost & ~retry]                     # the lost ones stop, on their last good torus
        active[stop], status[stop] = False, LOST
        good = ~lost & ~retry                       # the others take the step
        kept = t[good]
        K[kept], Q[kept], E[kept] = k[good], q[good], e[good]
        taken[kept] += 1
        if point is not None:                       # the angles of the points, and the actions of the moved tori
            phi[kept], J[kept] = phi_t[good], J[kept]+dJ[good]
        now[kept] = measure(kept)
        since[kept] = np.where(now[kept] < best[kept]/2, 0, since[kept]+1)
        best[kept] = np.minimum(best[kept], now[kept])
        active[kept[(since[kept] >= STALL) & (now[kept] > tolerance)]] = False      # stalled: not converged
    status[active & (now <= tolerance)] = CONVERGED
    return K, Q, E, taken, phi, status
