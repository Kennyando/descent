"""Exercise 5: one neuron as a classifier. Needs: numpy"""
import numpy as np


def sigmoid(z):
    # TODO
    raise NotImplementedError("write your code here, then delete this line")


def cross_entropy(p, y):
    """Average loss. Clip p so that log(0) never happens."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    # TODO
    raise NotImplementedError("write your code here, then delete this line")


def train(X, y, lr=0.5, steps=1000):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        # TODO: p = the neuron's output. The error signal is (p - y).
        # The gradients are X^T (p - y) / n for w, and mean(p - y) for b.
        raise NotImplementedError("write your code here, then delete this line")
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


X1 = np.array([[1.0], [-1.0]])
case("sigmoid(0)", 0.5)
case("sigmoid(np.array([-2, 2]))", [0.1192, 0.8808])
case("cross_entropy(np.array([0.9, 0.2]), np.array([1, 0]))", 0.1643)
case("cross_entropy(np.array([1.0, 0.0]), np.array([1, 0]))", 0, "perfect, and no log(0) error")
case("train(X1, np.array([1, 0]), lr=0.5, steps=1)[0]", [0.25], "a single step")
case("train(X1, np.array([1, 1]), lr=0.5, steps=1)[1]", 0.25)
rng = np.random.default_rng(2)
X = rng.normal(size=(300, 2))
y = (X[:, 0] + 2 * X[:, 1] > 0.5).astype(float)


def accuracy(w, b):
    return np.mean((X @ w + b > 0) == y)


case("accuracy(*train(X, y)) > 0.97", True, "learns to classify")

# Add your own tests here, for example:
# case("sigmoid(100)", 1)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
