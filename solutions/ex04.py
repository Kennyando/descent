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


# ---- checks: do not edit below ----
rng = np.random.default_rng(1)
X = rng.normal(size=(100, 3))
y = X @ np.array([1.5, -2.0, 0.5]) + 4
gw, gb = gradients(X, y, np.zeros(3), 0.0)
loss = lambda w, b: np.mean((X @ w + b - y) ** 2)
h = 1e-5
numeric = [(loss(h * d, 0) - loss(-h * d, 0)) / (2 * h) for d in np.eye(3)]
assert np.allclose(gw, numeric, atol=1e-4), "check the gradient for w"
assert np.isclose(gb, (loss(np.zeros(3), h) - loss(np.zeros(3), -h)) / (2 * h), atol=1e-4), "check the gradient for b"
w, b = train(X, y)
assert np.allclose(w, [1.5, -2, 0.5], atol=1e-3) and np.isclose(b, 4, atol=1e-3), "check train"
print("Learned:", w.round(3), round(float(b), 3))
print("All checks passed")
