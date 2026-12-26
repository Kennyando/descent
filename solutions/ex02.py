"""Exercise 2: linear regression by hand. Needs: numpy"""
import numpy as np


def predict(X, w, b):
    """One prediction per row of X."""
    # TODO: use @ to multiply X by w, then add b
    return X @ w + b  #SOL


def mse(y_hat, y):
    """Mean squared error."""
    # TODO
    return np.mean((y_hat - y) ** 2)  #SOL


def fit(X, y):
    """Return the best (w, b)."""
    # TODO: add a column of ones to X for the bias, then use
    # np.linalg.lstsq(A, y, rcond=None)[0] to get all the coefficients
    A = np.column_stack([X, np.ones(len(X))])  #SOL
    coef = np.linalg.lstsq(A, y, rcond=None)[0]  #SOL
    return coef[:-1], coef[-1]  #SOL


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


X = np.array([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0], [0.0, 4.0]])
y = X @ np.array([2.0, -1.0]) + 3
case("predict(np.array([[1, 2], [3, 0]]), np.array([1, 1]), 1)", [4, 4])
case("predict(X, np.array([0, 0]), 5)", [5, 5, 5, 5], "zero weights leave only the bias")
case("mse(np.array([3, 5]), np.array([4, 3]))", 2.5)
case("mse(y, y)", 0, "perfect predictions")
case("len(fit(X, y))", 2, hint="return two things: w, b")
case("fit(X, y)[0]", [2, -1], "the weights", hint="w is everything except the last coefficient")
case("fit(X, y)[1]", 3, "the bias")

# Add your own tests here, for example:
# case("mse(np.array([0, 0]), np.array([1, 3]))", 5)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
