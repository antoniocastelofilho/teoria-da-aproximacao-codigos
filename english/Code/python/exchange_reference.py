import numpy as np


def exchange_reference(x, e, ref):
    """New reference: local maxima of |e|, including
    the global maximum."""
    s = np.where(e >= 0, 1, -1)
    change = s[1:] != s[:-1]
    band = np.concatenate([[0], np.cumsum(change)])
    new = [int(i) for i in np.searchsorted(x, ref)]
    g = int(np.argmax(np.abs(e)))   # global maximum
    if np.all(np.diff(s[new]) != 0):    # signs alternate
        for j, i in enumerate(new):
            ids = np.flatnonzero(band == band[i])
            new[j] = int(ids[np.argmax(np.abs(e[ids]))])
    if g not in new:                # exchange one point
        j = int(np.searchsorted(new, g))
        if j == 0:
            same = s[new[0]] == s[g]
            new = [g] + (new[1:] if same else new[:-1])
        elif j == len(new):
            same = s[new[-1]] == s[g]
            new = (new[:-1] if same else new[1:]) + [g]
        else:
            new[j if s[new[j]] == s[g] else j - 1] = g
    return x[new]
