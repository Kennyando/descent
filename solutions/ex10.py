"""Exercise 10: prepare data for your YouTube predictor. Needs: numpy"""
import numpy as np


def views_at(ages, views, hour):
    """Estimate the views at an exact age, from readings at uneven ages (in hours).
    Return nan if the readings do not reach that age."""
    # TODO: add the point (0 hours, 0 views) at the front, then use np.interp
    if len(ages) == 0 or ages[-1] < hour:  #SOL
        return np.nan  #SOL
    return float(np.interp(hour, np.r_[0, ages], np.r_[0, views]))  #SOL


def targets(views):
    """views: one channel's 24 h views, oldest video first.
    Return log2(views / median of the EARLIER videos). The first is nan."""
    out = np.full(len(views), np.nan)
    # TODO: loop from index 1, using only the videos before each one
    for i in range(1, len(views)):  #SOL
        out[i] = np.log2(views[i] / np.median(views[:i]))  #SOL
    return out


def time_split(times, train=0.7, val=0.15):
    """Return index arrays (train, val, test), from oldest to newest."""
    # TODO: use np.argsort, then slice. Use round() for the cut points.
    order = np.argsort(times)  #SOL
    a, b = round(len(order) * train), round(len(order) * (train + val))  #SOL
    return order[:a], order[a:b], order[b:]  #SOL


# ---- checks: do not edit below ----
assert np.isclose(views_at([0.5, 1.5, 2.5], [100, 300, 400], 1), 200), "check views_at"
assert np.isclose(views_at([2.0], [100], 1), 50), "start from 0 views at 0 hours"
assert np.isnan(views_at([0.5, 1.5], [100, 300], 24)), "return nan if it is too early to know"
t = targets(np.array([100.0, 200.0, 75.0, 400.0]))
assert np.isnan(t[0]) and np.allclose(t[1:], [1, -1, 2]), "check targets"
times = np.array([5, 1, 9, 3, 7, 2, 8, 4, 10, 6])
tr, va, te = time_split(times, 0.6, 0.2)
assert (len(tr), len(va), len(te)) == (6, 2, 2), "check the split sizes"
assert times[tr].max() < times[va].min() and times[va].max() < times[te].min(), "never train on the future"
print("All checks passed")
