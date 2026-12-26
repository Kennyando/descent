"""Exercise 5: one neuron as a classifier. Needs: numpy"""
import numpy as np


def sigmoid(z):
    # TODO
    return 1 / (1 + np.exp(-z))  #SOL


def cross_entropy(p, y):
    """Average loss. Clip p so that log(0) never happens."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    # TODO
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))  #SOL


def train(X, y, lr=0.5, steps=1000):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        # TODO: p = the neuron's output. The error signal is (p - y).
        # The gradients are X^T (p - y) / n for w, and mean(p - y) for b.
        p = sigmoid(X @ w + b)  #SOL
        w = w - lr * X.T @ (p - y) / len(y)  #SOL
        b = b - lr * np.mean(p - y)  #SOL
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


X1 = np.array([[2.0], [-1.0]])
case("sigmoid(0)", 0.5)
case("sigmoid(np.array([-2, 2]))", [0.1192, 0.8808])
case("cross_entropy(np.array([0.9, 0.2]), np.array([1, 0]))", 0.1643)
case("cross_entropy(np.array([1.0, 0.0]), np.array([1, 0]))", 0, "perfect, and no log(0) error")
case("train(X1, np.array([1, 0]), lr=0.5, steps=1)[0]", [0.375], "a single step", hint="did the output go through sigmoid? Did you divide by n?")
case("train(X1, np.array([1, 1]), lr=0.5, steps=1)[1]", 0.25)
rng = np.random.default_rng(2)
X = rng.normal(size=(300, 2))
y = (X[:, 0] + 2 * X[:, 1] > 0.5).astype(float)


def mistakes(w, b):
    """Share of rows given the wrong label."""
    return np.mean((X @ w + b > 0) != y)


case("mistakes(*train(X, y))", 0.03, "share of wrong labels", below=True)

# Add your own tests here, for example:
# case("sigmoid(100)", 1)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
