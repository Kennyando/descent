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


A, B = np.array([[1.0], [3.0]]), np.array([[5.0]])  # A has mean 2 and std 1
X = np.array([[-1.0], [1.0]])
y = np.array([0.0, 4.0])
case("scale(A, B)[0]", [[-1], [1]])
case("scale(A, B)[1]", [[3]], "uses the training mean and std")
case("fit_ridge(X, y, 0)[0]", [2], "no penalty: ordinary regression")
case("fit_ridge(X, y, 1)[0]", [1], "the penalty shrinks the weight")
case("fit_ridge(X, y, 1)[1]", 2, "the bias is not shrunk")
X2 = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
case("fit_ridge(X2, np.array([6, 4, 2, 0]), 1)[0]", [1, 0.5], "two features")
case("best_lambda(X, y, X, np.array([0, 4]), [0, 1, 10])", 0, "validation agrees with training")
case("best_lambda(X, y, X, np.array([1, 3]), [0, 1, 10])", 1)
case("best_lambda(X, y, X, np.array([2, 2]), [0, 1, 10])", 10, "validation is flat")

# Add your own tests here, for example:
# case("fit_ridge(X, y, 3)[0]", [0.5])

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
