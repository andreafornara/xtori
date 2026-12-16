"""The figure of the resonances of invariant tori, in the plane of the amplitudes r_x, r_y (tori.r = sqrt(2 J)).

    xtori.resonance_map(tori)

Every torus is a dot. It is grey, or has the colour of the line that drives it most, the stronger the larger the part of
the line in its largest nonlinear harmonic (`share` in resonances.py). Yellow: not converged, red: lost.

The lines drawn are found from the tori:
    in colour   the lines that drive at least one torus with a share of SHOWN
    in black    the other lines on which the failed tori concentrate (lines_of_failures in resonances.py)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from .resonances import resonances, lines_of_failures, between_tori

SHOWN = .2
COLOURS = ['#2a78d6', '#008300', '#4a3aa7', '#e87ba4', '#1baf7a']       # again from the first one after five lines
GREY, YELLOW, RED, BLACK = '0.86', '#f5b700', '#d03b3b', '#191919'


def resonance_map(tori, order=20, size=9, ax=None):
    """The map of the tori and of their resonance lines up to |n_x| + |n_y| = order. size: of the dots [points^2].
    Returns the axes."""
    if ax is None:
        ax = plt.subplots(figsize=(8, 8), layout='constrained')[1]
    r = tori.r
    res = resonances(tori, order)
    lines, share = res['lines'], res['share']

    # The tori
    ok, lost = tori.converged, tori.diagnosis == 'lost'
    ax.scatter(*r[ok].T, s=size, color=GREY, lw=0)
    strongest = share.argmax(axis=1) if len(lines) else None    # the line that drives each torus most
    colours = {}                                                # line number: colour
    for k in range(len(lines)):
        driven = ok & (strongest == k)
        if np.any(share[driven, k] >= SHOWN):
            colours[k] = COLOURS[len(colours) % len(COLOURS)]
            ax.scatter(*r[driven].T, s=size, color=colours[k], alpha=share[driven, k], lw=0)
    for failed, colour, name in ((~ok & ~lost, YELLOW, 'not converged'), (lost, RED, 'lost')):
        if failed.any():
            ax.scatter(*r[failed].T, s=size, color=colour, lw=0, label=f'{name} ({failed.sum()})')

    # The lines: n.Q = p between the tunes of the converged tori
    for k in lines_of_failures(tori, lines):
        colours.setdefault(k, BLACK)
    good, triangles = between_tori(tori)
    curves = {}
    for k, colour in colours.items():
        nx, ny, p = lines[k]
        contour = ax.tricontour(triangles, tori.Q[good]@[nx, ny], levels=[p], colors=colour, linewidths=1.5,
                                linestyles='solid', zorder=3)
        pieces = contour.get_paths()[0].to_polygons(closed_only=False)
        if pieces:                                              # none: the line is outside the triangles
            curves[k] = equal_steps(max(pieces, key=len))
    write_names(ax, {k: line_name(*lines[k]) for k in curves}, curves, colours)

    unit = '' if tori.nemitt is None else r' [$\sigma$]'
    end = 1.03*r.max()
    ax.set(aspect='equal', xlim=(0, end), ylim=(0, end), xlabel='$r_x$'+unit, ylabel='$r_y$'+unit)
    if not ok.all():
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.07), ncols=2, frameon=False, markerscale=2)
    return ax


def equal_steps(points):
    """The curve through the points (r_x, r_y), as 101 points at equal distances along it."""
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    s = np.linspace(0, length[-1], 101)
    return np.stack([np.interp(s, length, points[:, 0]), np.interp(s, length, points[:, 1])], axis=1)


def line_name(nx, ny, p):
    """(2, -5, -1) -> 2Qx - 5Qy = -1"""
    def term(n, Q):
        return Q if abs(n) == 1 else f'{abs(n)}{Q}'
    if nx == 0:
        return f'${term(ny, "Q_y")} = {p}$'
    if ny == 0:
        return f'${term(nx, "Q_x")} = {p}$'
    return f'${term(nx, "Q_x")} {"-" if ny < 0 else "+"} {term(ny, "Q_y")} = {p}$'


def write_names(ax, names, curves, colours):
    """The name of every line along the line, at the point farthest from the other lines and names."""
    taken = dict(curves)                                # the points to stay away from: of the lines, then of the names
    for k, curve in curves.items():
        others = np.concatenate([points for m, points in taken.items() if m != k] or [[[np.inf, np.inf]]])
        free = [np.linalg.norm(others-x, axis=1).min() for x in curve[25:76]]
        i = 25+int(np.argmax(free))
        dx, dy = curve[i+5]-curve[i-5]
        angle = (np.degrees(np.arctan2(dy, dx))+90) % 180-90                            # never upside down
        above = np.radians(angle+90)
        ax.annotate(names[k], curve[i], xytext=(3*np.cos(above), 3*np.sin(above)), textcoords='offset points',
                    color=colours[k], rotation=angle, rotation_mode='anchor', ha='center', va='bottom', zorder=4,
                    path_effects=[withStroke(linewidth=3, foreground='white')])
        taken[f'name {k}'] = curve[i-10:i+11]
