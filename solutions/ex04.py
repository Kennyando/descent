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
import traceback

passed = total = 0
last_error = ""
HELP = {  # plain words for common error messages
    "core dimension": "the shapes around an @ do not fit. Print both shapes. Does one need .T?",
    "broadcast": "two arrays have shapes that do not fit together. Print both shapes",
    "inhomogeneous": "items of different lengths were mixed, such as a (w, b) pair. Unpack it first: w, b = ...",
    "UnboundLocalError": "used before it had a value. Inside a class, did you forget self. ?",
    "unpack": "a function returned a different number of things than you expected",
}


def case(call, want, note="", hint="", below=False):
    """Run one test. With below=True, the answer must be less than `want`."""
    global passed, total, last_error
    total += 1
    lines, ok = [], False
    short = lambda v: str(v) if len(str(v)) < 300 else str(v)[:300] + " ..."
    try:
        got = eval(call, globals())
        if got is None:
            lines = ["got: None. Did you forget to return?"]
        else:
            ok = got < want if below else np.shape(got) == np.shape(want) and np.allclose(got, want, atol=1e-3, equal_nan=True)
            lines = [f"expected: {'less than ' if below else ''}{short(want)}", f"got:      {short(got)}"]
            if not below and np.shape(got) != np.shape(want):
                lines.append(f"shapes:   expected {np.shape(want)}, got {np.shape(got)}")
            if hint:
                lines.append(f"hint:     {hint}")
    except NotImplementedError:
        lines = ["reached the placeholder. Write your code, then delete the raise line"]
    except Exception as e:
        here = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == case.__code__.co_filename and f.name != "case"]
        error = f"{type(e).__name__}: {e}"
        lines = [f"line {here[-1].lineno}:  {here[-1].line}"] if here else []
        lines += [error] + [f"hint: {text}" for key, text in HELP.items() if key in error]
        if str(lines) == last_error:
            lines = ["same error as above"]
        else:
            last_error = str(lines)
    passed += bool(ok)
    print("PASS " if ok else "FAIL ", call, f"  ({note})" if note else "")
    if not ok:
        print("\n".join("      " + line for line in lines))


X1, y1 = np.array([[1.0], [2.0]]), np.array([3.0, 5.0])  # y = 2x + 1
case("gradients(X1, y1, np.array([0.0]), 0.0)[0]", [-13], "the example from the lesson", hint="wrong sign? e is prediction minus actual")
case("gradients(X1, y1, np.array([0.0]), 0.0)[1]", -8)
case("gradients(X1, y1, np.array([2.0]), 1.0)[0]", [0], "no slope at the best answer")
case("train(X1, y1, lr=0.1, steps=1)[0]", [1.3], "a single step")
case("train(X1, y1, lr=0.1, steps=1)[1]", 0.8, hint="find both gradients first, then update both")
rng = np.random.default_rng(1)
X = rng.normal(size=(100, 3))
y = X @ np.array([1.5, -2.0, 0.5]) + 4
case("train(X, y)[0]", [1.5, -2, 0.5], "finds the true weights")
case("train(X, y)[1]", 4, "and the true bias")

# Add your own tests here, for example:
# case("train(X1, y1, steps=0)[1]", 0)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
