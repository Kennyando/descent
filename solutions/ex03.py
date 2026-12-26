"""Exercise 3: ridge regression. Needs: numpy"""
import numpy as np


def scale(X_train, X_val):
    """Scale both sets using the TRAINING mean and standard deviation."""
    # TODO
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)  #SOL
    return (X_train - mean) / std, (X_val - mean) / std  #SOL


def fit_ridge(X, y, lam):
    """Minimise MSE + lam * sum(w**2). X is already scaled, so b is the mean of y."""
    # TODO: w solves (X^T X / n + lam * I) w = X^T (y - b) / n
    # np.linalg.solve(A, c) solves A w = c, and np.eye(k) makes I
    n, k = X.shape  #SOL
    b = y.mean()  #SOL
    w = np.linalg.solve(X.T @ X / n + lam * np.eye(k), X.T @ (y - b) / n)  #SOL
    return w, b  #SOL


def best_lambda(X_train, y_train, X_val, y_val, lams):
    """Return the lambda with the lowest VALIDATION error."""
    # TODO: fit once per lambda and compare the validation MSE
    errors = []  #SOL
    for lam in lams:  #SOL
        w, b = fit_ridge(X_train, y_train, lam)  #SOL
        errors.append(np.mean((X_val @ w + b - y_val) ** 2))  #SOL
    return lams[int(np.argmin(errors))]  #SOL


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


A, B = np.array([[1.0], [3.0]]), np.array([[5.0]])  # A has mean 2 and std 1
X = np.array([[-1.0], [1.0]])
y = np.array([0.0, 4.0])
case("scale(A, B)[0]", [[-1], [1]])
case("scale(A, B)[1]", [[3]], "uses the training mean and std", hint="do not compute a new mean for X_val")
case("len(fit_ridge(X, y, 0))", 2, hint="return two things: w, b")
case("fit_ridge(X, y, 0)[0]", [2], "no penalty: ordinary regression")
case("fit_ridge(X, y, 1)[0]", [1], "the penalty shrinks the weight")
case("fit_ridge(X, y, 1)[1]", 2, "the bias is not shrunk")
X2 = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
case("fit_ridge(X2, np.array([6, 4, 2, 0]), 1)[0]", [1, 0.5], "two features")
case("best_lambda(X, y, X, np.array([0, 4]), [0.1, 3, 20])", 0.1, "validation agrees with training")
case("best_lambda(X, y, X, np.array([1.5, 2.5]), [0.1, 3, 20])", 3, hint="return the lambda itself, not its position")
case("best_lambda(X, y, X, np.array([2, 2]), [0.1, 3, 20])", 20, "validation is flat")

# Add your own tests here, for example:
# case("fit_ridge(X, y, 3)[0]", [0.5])

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
