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


# ---- checks: do not edit below ----
assert np.isclose(sigmoid(0), 0.5) and np.isclose(sigmoid(2), 0.880797), "check sigmoid"
assert np.isclose(cross_entropy(np.array([0.9, 0.2]), np.array([1, 0])), 0.164252, atol=1e-5), "check cross_entropy"
rng = np.random.default_rng(2)
X = rng.normal(size=(300, 2))
y = (X[:, 0] + 2 * X[:, 1] > 0.5).astype(float)
w, b = train(X, y)
acc = np.mean((sigmoid(X @ w + b) > 0.5) == y)
assert acc > 0.97, f"accuracy is only {acc:.2f}, check train"
print("Accuracy:", acc)
print("All checks passed")
