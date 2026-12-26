"""Exercise 4: gradient descent for linear regression. Needs: numpy"""
import numpy as np


def gradients(X, y, w, b):
    """Gradients of the MSE for w and b."""
    # TODO: e = predictions - y, then use the two formulas from the lesson
    e = X @ w + b - y  #SOL
    return 2 / len(y) * X.T @ e, 2 * e.mean()  #SOL


def train(X, y, lr=0.1, steps=500):
    """Start from zeros and return the learned (w, b)."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        # TODO: get the gradients, then step the opposite way
        gw, gb = gradients(X, y, w, b)  #SOL
        w = w - lr * gw  #SOL
        b = b - lr * gb  #SOL
    return w, b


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


X1, y1 = np.array([[1.0], [2.0]]), np.array([3.0, 5.0])  # y = 2x + 1
case("gradients(X1, y1, np.array([0.0]), 0.0)[0]", [-13], "work this one out by hand")
case("gradients(X1, y1, np.array([0.0]), 0.0)[1]", -8)
case("gradients(X1, y1, np.array([2.0]), 1.0)[0]", [0], "no slope at the best answer")
case("train(X1, y1, lr=0.1, steps=1)[0]", [1.3], "a single step")
case("train(X1, y1, lr=0.1, steps=1)[1]", 0.8)
rng = np.random.default_rng(1)
X = rng.normal(size=(100, 3))
y = X @ np.array([1.5, -2.0, 0.5]) + 4
case("train(X, y)[0]", [1.5, -2, 0.5], "finds the true weights")
case("train(X, y)[1]", 4, "and the true bias")

# Add your own tests here, for example:
# case("train(X1, y1, steps=0)[1]", 0)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
