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


# ---- checks: do not edit below ----
rng = np.random.default_rng(0)
X = rng.normal(5, 3, (60, 20))
y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 4, 60)
Xt, Xv = scale(X[:30], X[30:])
assert np.allclose(Xt.mean(axis=0), 0) and np.allclose(Xt.std(axis=0), 1), "check scale (training)"
assert not np.allclose(Xv.mean(axis=0), 0), "scale the validation set with the training numbers"
w0, b0 = fit_ridge(Xt, y[:30], 0)
w1, b1 = fit_ridge(Xt, y[:30], 1.0)
err = Xt @ w1 + b1 - y[:30]
assert np.allclose(Xt.T @ err / 30 + 1.0 * w1, 0), "check fit_ridge"
assert np.sum(w1**2) < np.sum(w0**2), "a bigger lambda should shrink the weights"
lams = [0, 0.01, 0.1, 0.3, 1, 3, 10]
lam = best_lambda(Xt, y[:30], Xv, y[30:], lams)
val = {l: np.mean((Xv @ fit_ridge(Xt, y[:30], l)[0] + b0 - y[30:]) ** 2) for l in lams}
assert lam == min(val, key=val.get), "check best_lambda"
print("Best lambda:", lam)
print("All checks passed")
