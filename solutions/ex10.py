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


# ---- tests: run this file to see your results ----
passed = total = 0


def case(call, want, note=""):
    """Run one test and show the call, the expected answer and yours."""
    global passed, total
    total += 1
    short = lambda v: str(v) if len(str(v)) < 300 else str(v)[:300] + " ..."
    try:
        got = eval(call, globals())
        ok = got is not None and np.shape(got) == np.shape(want) and np.allclose(got, want, atol=1e-3, equal_nan=True)
        why = f"      expected: {short(want)}\n      got:      {short(got)}"
        if got is None:
            why += "   (did you forget to return?)"
        elif np.shape(got) != np.shape(want):
            why += f"\n      shapes:   expected {np.shape(want)}, got {np.shape(got)}"
    except NotImplementedError:
        ok, why = False, "      not written yet"
    except Exception as e:
        ok, why = False, f"      error: {type(e).__name__}: {e}"
    passed += bool(ok)
    print("PASS " if ok else "FAIL ", call, f"  ({note})" if note else "")
    if not ok:
        print(why)


times = np.array([5, 1, 9, 3, 7, 2, 8, 4, 10, 6])
case("views_at([0.5, 1.5, 2.5], [100, 300, 400], 1)", 200, "halfway between two readings")
case("views_at([2.0], [100], 1)", 50, "starts from 0 views at 0 hours")
case("views_at([0.5, 1.5], [100, 300], 24)", np.nan, "too early to know")
case("views_at([], [], 1)", np.nan, "no readings at all")
case("targets(np.array([100.0, 200.0, 75.0, 400.0]))", [np.nan, 1, -1, 2])
case("targets(np.array([100.0]))", [np.nan], "a channel's first video")
case("[len(part) for part in time_split(times, 0.6, 0.2)]", [6, 2, 2])
case("sorted(times[time_split(times, 0.6, 0.2)[0]])", [1, 2, 3, 4, 5, 6], "train on the oldest")
case("sorted(times[time_split(times, 0.6, 0.2)[2]])", [9, 10], "test on the newest")

# Add your own tests here, for example:
# case("views_at([1.0, 3.0], [10, 30], 2)", 20)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
