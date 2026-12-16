"""An Xsuite line as maps in normalized coordinates. Nothing here knows tori.

    physical = closed orbit + scale W u,        u = (x, px, y, py) normalized,  scale = sqrt(geometric emittance)

W is exactly symplectic and turns the one-turn matrix into one rotation per plane, with x independent of px
(Courant-Snyder phase). It comes from the one-turn matrix at the closed orbit, not from the twiss W_matrix (not
symplectic to round-off). Then r = sqrt(2J) is the amplitude in beam sigmas. nemitt=None: scale 1 (unit coordinates).
The longitudinal plane is frozen (delta = 0): the maps are 4D.

    m = build_map(line, start, end, context, nemitt)    # once; then xtori.invariant(m, ...), xtori.propagative(m, ...)
    m.one_turn(x, px, y, py)   one turn from `start`, normalized at start -> normalized at start
    m.passage(x, px, y, py)    start -> end, normalized at start -> normalized at end (end None: one full turn)
    m.jacobian(x, px, y, py)   the derivative of one_turn, central differences
    m.tunes, m.mu (phase advance start -> end per plane, in units of 2 pi), m.noise, m.xp (numpy or cupy), m.info
NaN marks a lost particle.
"""
import time
from types import SimpleNamespace
import numpy as np

STEP = 1e-3                     # finite-difference step of the jacobian [sigma]
LINEAR_STEP = .1                # step of the 4th-order difference giving the linear matrix [sigma]
CHUNK = 10**6                   # particles per Xsuite call
BIG = 1000                      # a line with more elements is optimized for tracking
END = '_xtori_end'              # the marker put at the end of a passage
CPU = None                      # the default context
KERNELS = {}                    # compiled tracking kernels: (id(context), element classes) -> (context, kernels)
OMEGA = np.kron(np.eye(2), [[0., 1.], [-1., 0.]])


class Map(SimpleNamespace):
    """The maps of a line and its tracker (build_map)."""

    def __repr__(self):
        end = 'one turn' if self.info['end'] == self.info['start'] else self.info['end']
        return f"Map: {self.info['start']} -> {end}, Q = {self.tunes}"


# ------------------------------ linear algebra ----------------------------------------------------------------------

def courant_snyder_phase(W):
    """W with each pair of columns turned so that W[2a, 2a+1] = 0 (still symplectic)."""
    W = W.copy()
    for a in range(2):
        phi = np.arctan2(W[2*a, 2*a+1], W[2*a, 2*a])
        e, f = W[:, 2*a].copy(), W[:, 2*a+1].copy()
        W[:, 2*a], W[:, 2*a+1] = np.cos(phi)*e+np.sin(phi)*f, -np.sin(phi)*e+np.cos(phi)*f
    return W


def normal_form(R):
    """A real symplectic W with W^-1 R W = one rotation [[cos, sin], [-sin, cos]] per plane (R a stable one-turn
    matrix): the eigenvectors, then symplectic Gram-Schmidt and the Courant-Snyder phase."""
    W = np.zeros((4, 4))
    for v in np.linalg.eig(R)[1].T:
        c = np.imag(np.conj(v)@OMEGA@v)
        if c > 0:                                                   # one eigenvector of each mode
            a = int(np.argmax([np.sum(np.abs(v[2*b:2*b+2])**2) for b in range(2)]))   # its plane
            W[:, 2*a], W[:, 2*a+1] = np.sqrt(2)*(v/np.sqrt(c)).real, np.sqrt(2)*(v/np.sqrt(c)).imag
    form = lambda a, b: a@OMEGA@b
    e, f = W[:, 0], W[:, 1]/form(W[:, 0], W[:, 1])
    g, h = [v-form(v, f)*e+form(v, e)*f for v in (W[:, 2], W[:, 3])]   # minus the projection on the first plane
    return courant_snyder_phase(np.stack([e, f, g, h/form(g, h)], axis=1))


def rotation_angles(L):
    """The angles (in units of 2 pi, in [0, 1)) of a matrix made of one rotation per plane."""
    return np.array([np.arctan2(L[2*a, 2*a+1], L[2*a, 2*a])/(2*np.pi) % 1 for a in range(2)])


# ------------------------------ contexts ----------------------------------------------------------------------------

def array_module(context):
    """numpy for a CPU context, cupy for a GPU one."""
    import xobjects as xo
    if isinstance(context, xo.ContextCupy):
        import cupy
        return cupy
    return np


def gpu_context(device, cache=None):
    """An Xsuite GPU context whose compiled kernels stay on disk between runs (sorted kernel arguments give identical
    CUDA sources, so CuPy's disk cache in `cache` is reused). Large lines compile once (LHC: about 15 minutes)."""
    import os
    import xobjects as xo
    import xobjects.context_cupy as context_cupy
    from xobjects.context import classes_from_kernels
    if cache is not None:
        os.environ.setdefault('CUPY_CACHE_DIR', str(cache))
    context_cupy.classes_from_kernels = lambda kernels: sorted(classes_from_kernels(kernels), key=lambda c: c.__name__)
    return xo.ContextCupy(device=device)


# ------------------------------ the maps ----------------------------------------------------------------------------

def element_index(line, where):
    """Index in `line` of an element name, an index, or a position s [m] (the first element at s or after)."""
    if where is None:
        return 0
    if isinstance(where, str):
        return line.element_names.index(where)
    if isinstance(where, (int, np.integer)):
        return int(where) % len(line.element_names)
    s = np.asarray(line.get_s_elements())
    return int(np.searchsorted(s, float(where)-1e-9)) % len(line.element_names)


def as_map(line, start, end, context, nemitt, log):
    """`line` itself if it is a Map already (its place, context and emittance are those of build_map), or the map of the
    xt.Line."""
    if not isinstance(line, Map):
        return build_map(line, start, end, context, nemitt, log)
    assert start is None and end is None and context is None, 'the place and the context are set in build_map'
    return line


def build_map(line, start=None, end=None, context=None, nemitt=2.5e-6, log=print):
    """The maps of the xt.Line `line` (a copy: the line itself is not changed) on the Xsuite `context` (None: CPU),
    in beam sigmas of the normalized emittance nemitt [m] (None: scale 1). start, end: element names, indices or
    positions s [m]; the tori are at the entrance of these elements. end None: one full turn from start."""
    import xobjects as xo
    import xtrack as xt
    global CPU
    if context is None:
        CPU = CPU or xo.ContextCpu()
        context = CPU
    xp = array_module(context)

    # The line from `start`, with a marker at `end`, longitudinal plane frozen: one tracker (one kernel compilation,
    # shared by the lines of the same element classes on the same context), its closed orbit and W_matrix (twiss)
    clock = time.perf_counter()
    original, line = line, line.copy()
    i0 = element_index(line, start)
    i1 = None if end is None else element_index(line, end)
    names = line.element_names
    first, last = names[i0], None if i1 is None or i1 == i0 else names[i1]
    if last is not None:
        line.insert_element(name=END, element=xt.Marker(), index=i1)
    if i0:
        line.cycle(name_first_element=first)
    if len(line.element_names) > BIG:
        line.build_tracker(compile=False)
        line.optimize_for_tracking(compile=False, verbose=False, keep_markers=[END] if last else False)
        line.discard_tracker()
    key = (id(context), tuple(sorted(set(line.get_table().element_type))))
    _, kernels = KERNELS.setdefault(key, (context, {}))
    line.build_tracker(_context=context, compile=False)
    line.tracker._track_kernel = kernels    # compiled at the first call, once per configuration
    line.freeze_longitudinal(True)
    steps = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9)    # with the default steps the LHC matrix at +150 A has
    try:                                                    # det 1.003
        twiss = line.twiss4d(steps_R_matrix=steps)
    except xt.twiss.ClosedOrbitSearchError:                 # from the orbit of the line not cycled at `start`
        guess = original.copy()
        guess.build_tracker(_context=CPU or xo.ContextCpu())
        guess = guess.twiss4d().rows[first]
        guess = {k: float(guess[k][0]) for k in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
        twiss = line.twiss4d(steps_R_matrix=steps, co_guess=guess)
    co = np.array([twiss.x[0], twiss.px[0], twiss.y[0], twiss.py[0]])
    W0 = twiss.W_matrix[0][:4, :4]
    scale = float(np.sqrt(nemitt/(line.particle_ref.beta0[0]*line.particle_ref.gamma0[0])) if nemitt else 1.)
    log(f'{len(line.element_names)} elements, tracker on {type(context).__name__} ready in '
        f'{time.perf_counter()-clock:.0f} s')
    templates = {}

    def track(X, stop=None):
        """The physical coordinates X (4, n) tracked one turn (stop None) or up to the element `stop`; NaN for a lost
        particle. The particles are copies of kept templates (building them is slow), of a size rounded up to a
        power of 2."""
        out = xp.empty_like(X)
        for i in range(0, X.shape[1], CHUNK):
            part = X[:, i:i+CHUNK]
            size = min(CHUNK, max(1024, 1 << (part.shape[1]-1).bit_length()))
            if size not in templates:
                zero = xp.zeros(size)
                templates[size] = line.build_particles(x=zero, px=zero, y=zero, py=zero, zeta=0., delta=0.)
            p = templates[size].copy()
            for name, value in zip(('x', 'px', 'y', 'py'), part):
                getattr(p, name)[:len(value)] = value
            if stop is None:
                line.track(p, num_turns=1)
            else:
                line.track(p, num_turns=1, ele_stop=stop)
            order = xp.argsort(p.particle_id)[:part.shape[1]]          # the particles 0 ... n - 1
            block = xp.stack([p.x[order], p.px[order], p.y[order], p.py[order]])
            block[:, p.state[order] < 1] = xp.nan
            out[:, i:i+CHUNK] = block
        return out

    def normalized(co_in, W_in, co_out, W_out, stop=None):
        """The map in normalized coordinates: U (4, n) at the start -> (4, n) at the end."""
        forward, backward = xp.asarray(scale*W_in), xp.asarray(np.linalg.inv(W_out)/scale)
        orbit_in, orbit_out = xp.asarray(co_in)[:, None], xp.asarray(co_out)[:, None]
        return lambda U: backward@(track(orbit_in+forward@U, stop)-orbit_out)

    def derivative(mapping, U, h, order):
        """d(mapping)/dU at the points U (4, n) by central differences of order 2 or 4: (4, 4, n)."""
        shifts = [h, -h] if order == 2 else [2*h, h, -h, -2*h]
        eye = xp.eye(4)[:, :, None, None]                                      # (coordinate, direction)
        V = U[:, None, None, :]+eye*xp.asarray(shifts)[None, None, :, None]    # (4, direction, shift, n)
        F = mapping(V.reshape(4, -1)).reshape(V.shape)
        if order == 2:
            return (F[:, :, 0]-F[:, :, 1])/(2*h)
        return (-F[:, :, 0]+8*F[:, :, 1]-8*F[:, :, 2]+F[:, :, 3])/(12*h)

    def linear(mapping):
        """The matrix of `mapping` at 0: 4th-order central difference with step LINEAR_STEP (as Tori_testing)."""
        return to_host(derivative(mapping, xp.zeros((4, 1)), LINEAR_STEP, 4)[:, :, 0])

    # The closed orbit at start, refined by Newton in the twiss coordinates (not symplectic, but fine for a fixed
    # point), then the one-turn matrix, W, and the map in its coordinates
    mapping = normalized(co, W0, co, W0)
    U = xp.zeros((4, 1))
    for _ in range(4):
        F = mapping(U)-U
        U = U-xp.linalg.solve(derivative(mapping, U, 1e-2, 4)[:, :, 0]-xp.eye(4), F)
    co = co+scale*W0@to_host(U[:, 0])
    W = normal_form(W0@linear(normalized(co, W0, co, W0))@np.linalg.inv(W0))
    mapping = normalized(co, W, co, W)
    tunes = rotation_angles(linear(mapping))

    # The end: its orbit is the image of the closed orbit, its W the image of W turned to the Courant-Snyder phase
    if last is None:
        co_end, W_end, mu, passage = co, W, tunes, mapping
    else:
        co_end = to_host(track(xp.asarray(co)[:, None], END)[:, 0])
        M = linear(normalized(co, W, co_end, np.eye(4), END))                    # (physical at end)/scale per normalized at start
        W_end = courant_snyder_phase(M)
        passage = normalized(co, W, co_end, W_end, END)
        mu = rotation_angles(np.linalg.inv(W_end)@M)

    # The round-off of the maps: rms of M(U + d e) + M(U - d e) - 2 M(U) / sqrt(6), d = 1e-10, at 0.1 sigma
    def round_off(f):
        rng = np.random.default_rng(1)
        U = xp.asarray(rng.normal(size=(4, 256))*.1)
        e = rng.normal(size=(4, 256))
        e = xp.asarray(1e-10*e/np.linalg.norm(e, axis=0))
        return float(xp.sqrt(xp.nanmean((f(U+e)+f(U-e)-2*f(U))**2)/6))
    noise = round_off(mapping)
    log(f'Q = {tunes}, closed orbit residual {float(xp.abs(mapping(xp.zeros((4, 1)))).max()):.1e}, W symplectic to '
        f'{np.abs(W.T@OMEGA@W-OMEGA).max():.1e}, round-off of the map {noise:.1e} sigma')
    if last is not None:
        log(f'passage {first} -> {last}: phase advance {mu} (2 pi), W at the end symplectic to '
            f'{np.abs(W_end.T@OMEGA@W_end-OMEGA).max():.1e}')

    def columns(coordinates):
        """The coordinates (any shapes) as columns (4, n), and their common shape."""
        shape = xp.broadcast(*[xp.asarray(c) for c in coordinates]).shape
        return xp.stack([xp.broadcast_to(xp.asarray(c, dtype=float), shape).ravel() for c in coordinates]), shape

    def as_function(f):
        def apply(x, px, y, py):
            U, shape = columns((x, px, y, py))
            return tuple(v.reshape(shape) for v in f(U))
        return apply

    def jacobian(x, px, y, py):
        U, shape = columns((x, px, y, py))
        A = derivative(mapping, U, STEP, 2)
        return [[A[i, k].reshape(shape) for k in range(4)] for i in range(4)]

    info = dict(start=first, end=last or first, nemitt=nemitt, scale=scale, co_start=co.tolist(), W_start=W.tolist(),
                co_end=np.asarray(co_end).tolist(), W_end=np.asarray(W_end).tolist())
    return Map(one_turn=as_function(mapping), passage=as_function(passage), jacobian=jacobian,
               tunes=tunes, mu=mu, noise=noise, xp=xp, info=info)


def to_host(a):
    """numpy copy of an array, from the GPU if needed."""
    return a.get() if hasattr(a, 'get') else np.asarray(a)
