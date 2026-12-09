"""One Newton step, without calling the map.

A torus K (tori, 4, Nx, Ny) with tunes Q (tori, 2) is invariant when M(K(theta)) = K(theta + 2 pi Q).
The error E = M(K(theta)) - K(theta + 2 pi Q) is computed in solve.py and passed in.

A torus has two angles, or one (Ny = 1) when the y plane is at rest (Jy = 0). With one angle there is no tangent
and no normal in y: they are zero, and the y plane at rest is corrected by rest_plane_step. Q[:, 1] then holds the
tune of the plane at rest (fixed).

Tools:
    omega(u, v)                     symplectic product
    J_times(v)                      J v, the 90 degree turn in each plane
    frame(K)                        tangents L and normals N
Input of the step:
    twist(K, Q, V, W)               twist T (about 2 pi dQ/dJ) from small changes V of the tori and their images W
    neighbour_twist(...)            V, W from the neighbouring tori (solve.map_twist: from the map)
Core:
    step(...)                       correction dK, dQ
    rest_plane_step(...)            correction of the y plane at rest (one angle)
After the step:
    set_actions_and_origins(K, J)   set the actions to J and the angle origins to zero
    aim(K, phi, point)              the tori through points: angle of the point and change of the actions
"""
import numpy
from .fourier import fourier, shift, derivative, cut, harmonics, coefficients, action
np = numpy                                  # numpy, or cupy after solve.use


# ------------------------------ tools: symplectic product and frame -------------------------------------------------

def omega(u, v):
    """Symplectic product u_x v_px - u_px v_x + u_y v_py - u_py v_y at each angle, shape (tori, 1, Nx, Ny).

    The coordinate axis is kept, with size 1, so that the result multiplies a vector (tori, 4, Nx, Ny) directly."""
    ux, upx, uy, upy = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    vx, vpx, vy, vpy = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    product = ux*vpx-upx*vx+uy*vpy-upy*vy
    return product[:, None]


def J_times(v):
    """J v: (x, px) -> (-px, x) in each plane."""
    Jv = np.empty_like(v)
    Jv[:, 0] = -v[:, 1]
    Jv[:, 1] = v[:, 0]
    Jv[:, 2] = -v[:, 3]
    Jv[:, 3] = v[:, 2]
    return Jv


def frame(K):
    """Tangents L = [L_x, L_y], L_a = dK/dtheta_a, and normals N = [N_x, N_y], N = J L (L^T L)^-1.

    The normals are chosen so that omega(L_a, N_b) = 1 if a = b, else 0.
    One angle (y at rest): L_y = N_y = 0 and N_x = J L_x / |L_x|^2."""
    Lx = derivative(K, 0)                       # dK/dtheta_x
    JLx = J_times(Lx)
    Gxx = np.sum(Lx*Lx, axis=1)[:, None]        # L^T L, 2 x 2 at each angle
    if K.shape[-1] == 1:                        # one angle
        zero = np.zeros_like(Lx)
        return [Lx, zero], [JLx/Gxx, zero]
    Ly = derivative(K, 1)                       # dK/dtheta_y
    JLy = J_times(Ly)
    Gxy = np.sum(Lx*Ly, axis=1)[:, None]
    Gyy = np.sum(Ly*Ly, axis=1)[:, None]
    det = Gxx*Gyy-Gxy**2
    Nx = (JLx*Gyy-JLy*Gxy)/det                  # N = J L (L^T L)^-1
    Ny = (JLy*Gxx-JLx*Gxy)/det
    return [Lx, Ly], [Nx, Ny]


# ------------------------------ input of the step: the twist --------------------------------------------------------

def twist(K, Q, V, W):
    """Twist T (tori, 2, 2, 1, Nx, Ny): how the phase advance in one turn changes with the actions, at each angle.
    Its mean over the angles is 2 pi dQ/dJ. It also varies strongly with the angles, because the normals N are not
    exactly dK/dJ, and the Newton step needs that variation.

    Taken from two small changes of each torus, V = [V_0, V_1], and their images through the map, W = [W_0, W_1]
    (W_d = M(K + V_d) - M(K) to first order). For each direction d:

        dJ[c][d]     = omega(L_c, V_d)                          change of the action c
        dphase[c][d] = omega(W_d, N_c(+Q)) - omega(V_d, N_c)    change of the angle c in one turn

    Then T dJ = dphase, so T = dphase dJ^-1. With one angle only Txx, from the direction d = 0:
    Txx = dphase[x][0] / dJ[x][0].

    V, W come from the neighbouring tori (neighbour_twist) or from the map (solve.map_twist)."""
    L, Nn = frame(K)
    N_after = [shift(v, Q) for v in Nn]                     # normals at theta + 2 pi Q
    dJ = [[None, None], [None, None]]
    dphase = [[None, None], [None, None]]
    for d in range(2):                                      # the two changes
        for c in range(2):                                  # x, y
            dJ[c][d] = omega(L[c], V[d])
            dphase[c][d] = omega(W[d], N_after[c])-omega(V[d], Nn[c])
    if K.shape[-1] == 1:                                    # one angle
        Txx = dphase[0][0]/dJ[0][0]
        Txy = Tyx = Tyy = np.zeros_like(Txx)
    else:
        det = dJ[0][0]*dJ[1][1]-dJ[0][1]*dJ[1][0]           # determinant of dJ
        Txx = (dphase[0][0]*dJ[1][1]-dphase[0][1]*dJ[1][0])/det   # T = dphase dJ^-1
        Txy = (dphase[0][1]*dJ[0][0]-dphase[0][0]*dJ[0][1])/det
        Tyx = (dphase[1][0]*dJ[1][1]-dphase[1][1]*dJ[1][0])/det
        Tyy = (dphase[1][1]*dJ[0][0]-dphase[1][0]*dJ[0][1])/det
    T = np.stack([np.stack([Txx, Txy], axis=1), np.stack([Tyx, Tyy], axis=1)], axis=1)
    return np.where(np.isfinite(T), T, 0)                   # T = 0 where a neighbour is lost or dJ is singular


def neighbour_twist(K, image, Q, pairs, t):
    """Twist T (len(t), 2, 2, 1, Nx, Ny) of the tori t, from their neighbouring tori (no map call): in each of the two
    directions d

        V_d = K[plus] - K[minus]
        W_d = M(K[plus]) - M(K[minus])

    image: M(K), needed for the neighbours of t. pairs: (tori, 2, 2), indices of the (minus, plus) neighbours. All
    tori have their angle origins at zero (set_actions_and_origins), so the neighbours are aligned. See twist."""
    V, W = [], []
    for d in range(2):
        minus, plus = pairs[t, d, 0], pairs[t, d, 1]
        V.append(K[plus]-K[minus])
        W.append(image[plus]-image[minus])
    return twist(K[t], Q[t], V, W)


def origins(K):
    """The angle origins (tori, 2) of the tori K: the phases of their main harmonics, (1, 0) of z_x and (0, 1) of z_y
    (0 with one angle); set_actions_and_origins puts them at 0, and a point at angle phi goes to phi + origins."""
    cx, cy = coefficients(K)
    a = np.zeros((len(K), 2))
    a[:, 0] = np.angle(cx[:, 1, 0])
    if K.shape[-1] > 1:
        a[:, 1] = np.angle(cy[:, 0, 1])
    return a


# ------------------------------ core: the Newton correction ---------------------------------------------------------

def step(K, Q, E, T, band, resonance):
    """Newton correction dK (tori, 4, Nx, Ny) and dQ (tori, 2).

    dK is written in the frame, dK = xi_Lx L_x + xi_Ly L_y + xi_Nx N_x + xi_Ny N_y, where

        normal:   xi_N(theta) - xi_N(theta + 2 pi Q) = eta_N
        tangent:  xi_L(theta) - xi_L(theta + 2 pi Q) = eta_L - T xi_N + 2 pi dQ

    and eta are the parts of -E along the frame at theta + 2 pi Q. With one angle the y terms are zero, and the
    correction of the y plane at rest is added (rest_plane_step).

    E is cut to band and dK is cut back to band. The xi go up to band + 1, because x - i px carries
    e^{i theta_x}: harmonic m of xi becomes m + 1 in dK."""
    E = cut(E, band)
    [Lx, Ly], [Nx, Ny] = frame(K)
    Lx_after, Ly_after = shift(Lx, Q), shift(Ly, Q)         # frame at theta + 2 pi Q, where E is
    Nx_after, Ny_after = shift(Nx, Q), shift(Ny, Q)

    # parts of -E along the frame at theta + 2 pi Q
    eta_Nx = -omega(Lx_after, E)                            # along N_x
    eta_Ny = -omega(Ly_after, E)                            # along N_y
    eta_Lx = -omega(E, Nx_after)                            # along L_x
    eta_Ly = -omega(E, Ny_after)                            # along L_y

    # Both equations read xi(theta) - xi(theta + 2 pi Q) = right side,
    # so xi_m = (right side)_m / (1 - e^{2 pi i m.Q}).
    # Left at 0: m = 0, harmonics beyond band + 1, and divisors smaller than `resonance`.
    mx, my = harmonics(K)
    # One tune per torus, shape (tori,). reshape(-1, 1, 1, 1) makes it (tori, 1, 1, 1): -1 keeps the tori, the
    # three 1s are empty axes for the coordinate and the two harmonic numbers. Then mx*Qx, with mx (Nx, Ny), repeats
    # each tune over all the harmonics and gives the divisor (tori, 1, Nx, Ny), the same shape as eta.
    Qx = Q[:, 0].reshape(-1, 1, 1, 1)
    Qy = Q[:, 1].reshape(-1, 1, 1, 1)
    divisor = 1-np.exp(2j*np.pi*(mx*Qx+my*Qy))
    inside = (np.abs(mx) <= band+1) & (np.abs(my) <= band+1)
    inside[0, 0] = False                                    # m = 0
    keep = inside & (np.abs(divisor) >= resonance)          # away from resonances
    divide = np.zeros(divisor.shape, dtype=complex)
    divide[keep] = 1/divisor[keep]

    # normal equation: xi_N(theta) - xi_N(theta + 2 pi Q) = eta_N
    # eta_N is how far M(K) lands off the torus. For an invariant torus it is 0, and so is xi_N.
    xi_Nx = fourier(eta_Nx, divide)
    xi_Ny = fourier(eta_Ny, divide)

    # tangent equation: xi_L(theta) - xi_L(theta + 2 pi Q) = eta_L - T xi_N + 2 pi dQ
    # eta_L is how far M(K) lands along the torus from K(theta + 2 pi Q). For an invariant torus with the right
    # tunes it is 0. If only the tunes are wrong, eta_L is a constant (the missing rotation): dQ corrects it.
    # The part of eta_L that varies with theta is corrected by xi_L, which moves the points along the torus.
    right_x = eta_Lx-(T[:, 0, 0]*xi_Nx+T[:, 0, 1]*xi_Ny)    # right side without dQ
    right_y = eta_Ly-(T[:, 1, 0]*xi_Nx+T[:, 1, 1]*xi_Ny)
    dQx = -np.mean(right_x, axis=(1, 2, 3))/(2*np.pi)       # 2 pi dQ = -mean(right side)
    dQy = -np.mean(right_y, axis=(1, 2, 3))/(2*np.pi)
    xi_Lx = fourier(right_x, divide)                        # m = 0 is left out, dQ takes care of it
    xi_Ly = fourier(right_y, divide)

    # the correction: move each point by xi_L along the tangents and by xi_N along the normals
    dK = xi_Lx*Lx+xi_Ly*Ly+xi_Nx*Nx+xi_Ny*Ny
    if K.shape[-1] == 1:                                    # one angle: and in the y plane at rest
        dK = dK+rest_plane_step(Lx, Nx, Q, E, band, resonance)
    dQ = np.column_stack([dQx, dQy])                        # (tori, 2)
    return cut(dK, band), dQ


def rest_plane_step(Lx, Nx, Q, E, band, resonance):
    """Correction dK (tori, 4, Nx, 1) in the y plane at rest, for tori with one angle.

    U, V: the y and py directions, made symplectically orthogonal to the plane of the torus (L_x, N_x), so that
    omega(U, L_x) = omega(U, N_x) = 0, the same for V, and omega(U, V) = w (about 1). The correction is
    dK = alpha U + beta V. In U, V the map is taken as the linear rotation of the plane at rest by its tune
    Qr = Q[:, 1], which turns zeta = alpha - i beta into e^{2 pi i Qr} zeta. Then

        e^{2 pi i Qr} zeta(theta) - zeta(theta + 2 pi Qx) = eta

    where eta = (part of -E along U) - i (part of -E along V), at theta + 2 pi Q. Harmonic by harmonic:

        zeta_m = eta_m / (e^{2 pi i Qr} - e^{2 pi i m Qx})

    left at 0 beyond band and where the divisor is smaller than `resonance`. The map is not exactly this rotation
    (detuning, coupling), so here Newton is not quadratic: the error in the plane at rest decreases by a constant
    factor at each step. For a map that keeps y = py = 0 (2D Henon) eta is zero."""
    e_y = np.zeros_like(Lx)
    e_y[:, 2] = 1                                           # the y direction
    e_py = np.zeros_like(Lx)
    e_py[:, 3] = 1                                          # the py direction
    U = e_y-omega(e_y, Nx)*Lx+omega(e_y, Lx)*Nx             # omega-orthogonal to L_x and N_x
    V = e_py-omega(e_py, Nx)*Lx+omega(e_py, Lx)*Nx
    U_after, V_after = shift(U, Q), shift(V, Q)             # at theta + 2 pi Q, where E is
    w = omega(U_after, V_after)
    eta_U = -omega(E, V_after)/w                            # part of -E along U
    eta_V = -omega(U_after, E)/w                            # part of -E along V
    eta = eta_U-1j*eta_V

    mx, _ = harmonics(Lx)
    Qx = Q[:, 0].reshape(-1, 1, 1, 1)                       # (tori, 1, 1, 1), as in step
    Qr = Q[:, 1].reshape(-1, 1, 1, 1)
    divisor = np.exp(2j*np.pi*Qr)-np.exp(2j*np.pi*mx*Qx)
    keep = (np.abs(mx) <= band) & (np.abs(divisor) >= resonance)
    divide = np.zeros(divisor.shape, dtype=complex)
    divide[keep] = 1/divisor[keep]
    zeta = np.fft.ifft2(np.fft.fft2(eta)*divide)            # complex: no .real here
    alpha = zeta.real
    beta = -zeta.imag
    return alpha*U+beta*V


# ------------------------------ after the step: actions and angle origins -------------------------------------------

def set_actions_and_origins(K, J):
    """The same tori K, with their actions set to J (tori, 2) and their angle origins at zero.

    Why: the same torus can be written with any origin of the angles, and a Newton step does not keep the actions
    exactly. This picks one torus and one origin, the same way at every step.

    Both are set on the main harmonic of each plane, (1, 0) of x - i px and (0, 1) of y - i py
    (on a circle, x - i px = sqrt(2 Jx) e^{i theta_x} is only this harmonic):

    - origins: shifting the angles by phi multiplies harmonic m by e^{-i m.phi}. phi is chosen so that the main
      harmonics become real and positive (on a circle: theta_x = 0 where x is largest and px = 0).
    - actions: the main harmonic (1, 0) adds |c|^2 / 2 to Jx and nothing to Jy. Its size is changed so that Jx
      becomes the target; the same with (0, 1) for Jy. All the other harmonics are left as they are.

    One angle (y at rest): there is no harmonic (0, 1); only the x origin and Jx are set."""
    points = K.shape[-2]*K.shape[-1]                # number of angles on the grid
    one_angle = K.shape[-1] == 1
    J_now = action(K)                               # moving the origins does not change the actions
    cx, cy = coefficients(K)
    mx, my = harmonics(K)

    # origins
    # One origin angle per torus, shape (tori,). reshape(-1, 1, 1) makes it (tori, 1, 1): -1 keeps the tori, the
    # two 1s are empty axes for the two harmonic numbers. Then mx*phi_x, with mx (Nx, Ny), repeats each angle over
    # all the harmonics and gives (tori, Nx, Ny), the same shape as cx.
    phi_x = np.angle(cx[:, 1, 0]).reshape(-1, 1, 1)
    phi_y = 0 if one_angle else np.angle(cy[:, 0, 1]).reshape(-1, 1, 1)
    move = np.exp(-1j*(mx*phi_x+my*phi_y))              # e^{-i m.phi} for every torus and harmonic m
    cx = cx*move
    cy = cy*move

    # actions
    size_x = np.abs(cx[:, 1, 0])**2+2*(J[:, 0]-J_now[:, 0])    # |c_new|^2 that gives Jx = J_target
    cx[:, 1, 0] = np.sqrt(np.maximum(size_x, 0))                # (0 if J_target cannot be reached)
    if not one_angle:
        size_y = np.abs(cy[:, 0, 1])**2+2*(J[:, 1]-J_now[:, 1])
        cy[:, 0, 1] = np.sqrt(np.maximum(size_y, 0))

    # back to the grid: x = Re z, px = -Im z
    zx = np.fft.ifft2(cx)*points
    zy = np.fft.ifft2(cy)*points
    K_new = np.empty_like(K)
    K_new[:, 0] = zx.real
    K_new[:, 1] = -zx.imag
    K_new[:, 2] = zy.real
    K_new[:, 3] = -zy.imag
    return K_new


def aim(K, phi, point):
    """The tori through points: the angle phi (tori, 2) of the point on each torus K and the change dJ (tori, 2) of
    its actions that bring K(phi) to the point, to first order,

        a_x L_x + a_y L_y + dJ_x N_x + dJ_y N_y = point - K(phi)        all at theta = phi

    (one angle: a_x, dJ_x from x, px). Returns phi + a and dJ. The torus itself is not changed here:
    set_actions_and_origins(K, J + dJ) then resizes its main harmonics (the next Newton step brings the rest)."""
    at = shift(K, phi/(2*np.pi))                        # at(theta) = K(theta + phi): the point at theta = 0
    L, Nn = frame(at)
    A = np.stack([v[:, :, 0, 0] for v in (L[0], L[1], Nn[0], Nn[1])], axis=2)     # (tori, 4, 4) at the point
    miss = point-at[:, :, 0, 0]
    xi = np.zeros((len(K), 4))
    if K.shape[-1] == 1:
        xi[:, [0, 2]] = np.linalg.solve(A[:, :2][:, :, [0, 2]], miss[:, :2, None])[..., 0]
    else:
        xi = np.linalg.solve(A, miss[:, :, None])[..., 0]
    return phi+xi[:, :2], xi[:, 2:]
