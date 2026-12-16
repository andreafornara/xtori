"""The resonance lines of tori made by hand, with known tunes, harmonics and failures (no line, no tracking).
Run: python -m pytest tests (or python tests/test_resonances.py)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import xtori
from xtori.resonances import lines_of_failures

DRIVING = (3, -6, -1)           # this line drives the tori near it
FAILING = (5, -11, -2)          # the tori on this line are not converged


def tori_by_hand(n=70):
    """n x n tori up to r = 6, with a harmonic of the line DRIVING and one that belongs to no line."""
    r = np.stack(np.meshgrid(6*(np.arange(n)+.5)/n, 6*(np.arange(n)+.5)/n), axis=-1).reshape(-1, 2)
    Jx, Jy = (r**2/2).T
    Q = np.stack([.31+5e-4*(Jx-Jy), .32-5e-4*Jx], axis=1)

    def distance(line):                                                 # of the tunes from the line
        return np.abs(Q@line[:2]-line[2])/np.hypot(*line[:2])
    nx, ny, _ = DRIVING
    B = 12
    c = np.zeros((len(r), 2, 2*B+1, 2*B+1), complex)
    c[:, 0, B+1, B], c[:, 1, B, B+1] = r[:, 0], r[:, 1]                 # the linear harmonics
    c[:, 0, B, B] = 1e-3*r[:, 0]                                        # the harmonic (0, 0): of no line
    c[:, 0, B+1+nx, B+ny] = 1e-3*r[:, 0]*1e-4/(distance(DRIVING)+1e-5)

    # Not converged: the tori on the line FAILING, and 1 % of all, anywhere
    failed = (distance(FAILING) < 5e-5) | (np.random.default_rng(0).uniform(size=len(r)) < .01)
    Q[failed] = np.nan
    return xtori.InvariantTori(J=r**2/2, Q=Q, blocks=[(np.arange(len(r)), c)], converged=~failed, point=None,
                               nemitt=2.5e-6, diagnosis=np.where(failed, 'not converged', 'converged'))


def test_lines():
    """The line that drives the tori and the line of the failures are found, and no other one."""
    tori = tori_by_hand()
    res = xtori.resonances(tori, order=20)
    lines, share = [tuple(int(v) for v in line) for line in res['lines']], res['share']
    assert share.max() <= 1
    strong = {lines[k] for k in np.flatnonzero(np.any(share[tori.converged] >= .2, axis=0))}
    failing = [lines[k] for k in lines_of_failures(tori, res['lines'])]
    print(f'{len(lines)} lines, driving {strong}, of the failures {failing}')
    assert strong == {DRIVING} and failing == [FAILING]


def test_map():
    """The figure has the names of these two lines."""
    names = {text.get_text() for text in xtori.resonance_map(tori_by_hand()).texts}
    print(f'names on the map {names}')
    assert names == {'$3Q_x - 6Q_y = -1$', '$5Q_x - 11Q_y = -2$'}


if __name__ == '__main__':
    test_lines()
    test_map()
