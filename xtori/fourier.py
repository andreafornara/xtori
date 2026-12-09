"""Operations along the angles theta = (theta_x, theta_y).

A function of the angles is stored on an Nx x Ny grid, the last two axes of an array. A torus with the y plane at
rest has one angle: Ny = 1, the only harmonic in y is my = 0. Each operation is an FFT, a multiplication of each
harmonic m = (mx, my) by a number, and an inverse FFT.

    harmonics(f)          the harmonic numbers mx, my of the FFT bins
    fourier(f, factor)    multiply harmonic m by factor[m]
    shift(f, Q)           f(theta + 2 pi Q)
    derivative(f, a)      df/dtheta_a
    cut(f, band)          drop the harmonics beyond band
    coefficients(K)       harmonics of x - i px and y - i py
    action(K)             actions Jx, Jy
    spectra(K, band)      the coefficients as a numpy array (tori, 2, 2 band_x + 1, 2 band_y + 1)
"""
import numpy
np = numpy                                  # numpy, or cupy after solve.use


def harmonics(f):
    """mx, my (Nx, Ny): bin [i, j] of the FFT of f holds the harmonic (mx[i, j], my[i, j]).

    Along each angle the bins are 0, 1, ..., (N-1)/2, -(N-1)/2, ..., -1."""
    Nx, Ny = f.shape[-2], f.shape[-1]
    mx, my = np.meshgrid(np.fft.fftfreq(Nx, 1/Nx), np.fft.fftfreq(Ny, 1/Ny), indexing='ij')
    return mx, my


def fourier(f, factor):
    """Multiply harmonic m of f by factor[m].

    f: (..., Nx, Ny), any function of the angles.
    factor: (Nx, Ny), or with a leading tori axis."""
    c = np.fft.fft2(f)                      # FFT over the last two axes
    c = c*factor
    return np.fft.ifft2(c).real             # back to the grid


def shift(f, Q):
    """f(theta + 2 pi Q): harmonic m times exp(2 pi i m.Q).

    f: (tori, k, Nx, Ny). Q: (tori, 2)."""
    mx, my = harmonics(f)
    # One tune per torus, shape (tori,). reshape(-1, 1, 1, 1) makes it (tori, 1, 1, 1): -1 keeps the tori, the
    # three 1s are empty axes for the coordinate and the two harmonic numbers. Then mx*Qx, with mx (Nx, Ny), repeats
    # each tune over all the harmonics and gives (tori, 1, Nx, Ny), which multiplies f (tori, k, Nx, Ny) for every
    # coordinate.
    Qx = Q[:, 0].reshape(-1, 1, 1, 1)
    Qy = Q[:, 1].reshape(-1, 1, 1, 1)
    rotation = np.exp(2j*np.pi*(mx*Qx+my*Qy))
    return fourier(f, rotation)


def derivative(f, a):
    """df/dtheta_a, a = 0 for theta_x, 1 for theta_y: harmonic m times i m_a."""
    mx, my = harmonics(f)
    m = mx if a == 0 else my
    return fourier(f, 1j*m)


def cut(f, band):
    """f with the harmonics beyond band (|mx| > band or |my| > band) set to zero."""
    mx, my = harmonics(f)
    inside = (np.abs(mx) <= band) & (np.abs(my) <= band)
    return fourier(f, inside)


def coefficients(K):
    """Fourier coefficients cx, cy (tori, Nx, Ny) of zx = x - i px and zy = y - i py:
    z(theta) = sum_m c[m] e^{i m.theta}."""
    points = K.shape[-2]*K.shape[-1]                    # number of angles on the grid
    x, px, y, py = K[:, 0], K[:, 1], K[:, 2], K[:, 3]
    zx = x-1j*px                                        # sqrt(2 Jx) e^{i theta_x} on a circle
    zy = y-1j*py
    cx = np.fft.fft2(zx)/points                         # fft2 is not normalised; now c[m] is the amplitude
    cy = np.fft.fft2(zy)/points
    return cx, cy


def action(K):
    """Actions Jx, Jy of the tori K, shape (tori, 2):

        Jx = 1/2 sum_m mx (|cx[m]|^2 + |cy[m]|^2)
        Jy = 1/2 sum_m my (|cx[m]|^2 + |cy[m]|^2)

    For a circle only cx[1, 0] = sqrt(2 Jx) and cy[0, 1] = sqrt(2 Jy) are nonzero. With coupling both planes
    contribute to each action."""
    cx, cy = coefficients(K)
    mx, my = harmonics(K)
    power = np.abs(cx)**2+np.abs(cy)**2
    Jx = 0.5*np.sum(mx*power, axis=(1, 2))
    Jy = 0.5*np.sum(my*power, axis=(1, 2))
    return np.stack([Jx, Jy], axis=1)


def to_host(a):
    """numpy copy of an array, from the GPU if needed."""
    return a.get() if hasattr(a, 'get') else numpy.asarray(a)


def spectra(K, band):
    """c (tori, 2, 2 band_x + 1, 2 band_y + 1): the Fourier coefficients c[t, a, band_x + m_x, band_y + m_y] of
    z_a = x_a - i px_a, |m_a| <= band_a; zero where the grid has no such harmonic (one angle)."""
    cx, cy = coefficients(K)
    cx, cy = to_host(cx), to_host(cy)
    Nx, Ny = K.shape[-2], K.shape[-1]
    bx, by = min(band[0], (Nx-1)//2), min(band[1], (Ny-1)//2)  # the harmonics the grid has
    mx, my = numpy.arange(-bx, bx+1), numpy.arange(-by, by+1)
    rows, columns = numpy.ix_(mx % Nx, my % Ny)                    # their FFT bins
    c = numpy.zeros((len(K), 2, 2*band[0]+1, 2*band[1]+1), complex)
    c[:, 0, band[0]-bx:band[0]+bx+1, band[1]-by:band[1]+by+1] = cx[:, rows, columns]
    c[:, 1, band[0]-bx:band[0]+bx+1, band[1]-by:band[1]+by+1] = cy[:, rows, columns]
    return c

