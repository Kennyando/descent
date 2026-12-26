"""Worked example: backprop through a layer that SQUARES
its values. The exercise uses ReLU and has more parameters.

    Z = X @ W      H = Z**2      y_hat = sum of each row of H
"""
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(5, 3))
y = rng.normal(size=5)
W = rng.normal(size=(3, 2))


def forward(W):
    Z = X @ W
    H = Z**2
    return Z, H, H.sum(axis=1)


def backward(W):
    Z, H, y_hat = forward(W)
    n = len(X)
    # Start at the loss and work backwards, one step at a time
    d_out = 2 * (y_hat - y) / n          # shape (5,)
    # Each H fed straight into the sum, so it gets that signal.
    # [:, None] turns (5,) into (5, 1), to match H's 2 columns
    d_H = d_out[:, None] * np.ones(H.shape)   # shape (5, 2)
    # Squaring has slope 2z: multiply element by element with *
    d_Z = d_H * 2 * Z                    # shape (5, 2)
    # Z = X @ W, so W's gradient is (input).T @ (signal)
    return X.T @ d_Z                     # shape (3, 2)


g = backward(W)
print(g.shape == W.shape)  # → True

# Check one entry by nudging that weight up and down
loss = lambda W: np.mean((forward(W)[2] - y) ** 2)
up, down = W.copy(), W.copy()
up[0, 1] += 1e-6
down[0, 1] -= 1e-6
numeric = (loss(up) - loss(down)) / 2e-6
print(np.isclose(g[0, 1], numeric, atol=1e-4))  # → True

# Updating several arrays at once, with a list and zip
params = [np.array([1.0, 2.0]), np.array([10.0])]
changes = [np.array([0.5, 0.5]), np.array([3.0])]
print([p + c for p, c in zip(params, changes)])  # → [array([1.5, 2.5]), array([13.])]
