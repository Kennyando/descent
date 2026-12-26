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


# ---- checks: do not edit below ----
X = np.array([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0], [0.0, 4.0]])
y = X @ np.array([2.0, -1.0]) + 3
assert np.allclose(predict(X, np.array([1.0, 1.0]), 1), [4, 4, 4, 5]), "check predict"
assert np.isclose(mse(np.array([3.0, 5.0]), np.array([4.0, 3.0])), 2.5), "check mse"
w, b = fit(X, y)
assert np.allclose(w, [2, -1]) and np.isclose(b, 3), "check fit"
print("All checks passed")
