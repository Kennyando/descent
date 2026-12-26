"""Exercise 2: linear regression by hand. Needs: numpy"""
import numpy as np


def predict(X, w, b):
    """One prediction per row of X."""
    # TODO: use @ to multiply X by w, then add b
    raise NotImplementedError("write your code here, then delete this line")


def mse(y_hat, y):
    """Mean squared error."""
    # TODO
    raise NotImplementedError("write your code here, then delete this line")


def fit(X, y):
    """Return the best (w, b)."""
    # TODO: add a column of ones to X for the bias, then use
    # np.linalg.lstsq(A, y, rcond=None)[0] to get all the coefficients
    raise NotImplementedError("write your code here, then delete this line")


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


X = np.array([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0], [0.0, 4.0]])
y = X @ np.array([2.0, -1.0]) + 3
case("predict(np.array([[1, 2], [3, 0]]), np.array([1, 1]), 1)", [4, 4])
case("predict(X, np.array([0, 0]), 5)", [5, 5, 5, 5], "zero weights leave only the bias")
case("mse(np.array([3, 5]), np.array([4, 3]))", 2.5)
case("mse(y, y)", 0, "perfect predictions")
case("fit(X, y)[0]", [2, -1], "the weights")
case("fit(X, y)[1]", 3, "the bias")

# Add your own tests here, for example:
# case("mse(np.array([0, 0]), np.array([1, 3]))", 5)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
