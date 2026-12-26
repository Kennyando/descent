"""Exercise 7: backpropagation from scratch. Needs: numpy"""
import numpy as np


def forward(X, params):
    W1, b1, W2, b2 = params
    Z = X @ W1 + b1
    H = np.maximum(0, Z)
    return Z, H, H @ W2 + b2


def backward(X, y, params):
    """Gradients of the MSE, in the same order as params."""
    W1, b1, W2, b2 = params
    Z, H, y_hat = forward(X, params)
    n = len(X)
    # TODO: try it from memory before you look back at the lesson
    raise NotImplementedError("write your code here, then delete this line")


def train(X, y, params, lr=0.05, steps=3000):
    for _ in range(steps):
        # TODO: update every array in params
        raise NotImplementedError("write your code here, then delete this line")
    return params


# ---- checks: do not edit below ----
rng = np.random.default_rng(4)
X = rng.uniform(-2, 2, (80, 1))
y = np.sin(2 * X)
params = [rng.normal(0, 0.5, (1, 16)), rng.normal(0, 0.5, 16), rng.normal(0, 0.5, (16, 1)), np.zeros(1)]
loss = lambda ps: np.mean((forward(X, ps)[2] - y) ** 2)
names = ["W1", "b1", "W2", "b2"]
for i, g in enumerate(backward(X, y, params)):
    assert g.shape == params[i].shape, f"{names[i]}: the gradient has the wrong shape"
    for idx in list(np.ndindex(g.shape))[:5]:
        up, down = [p.copy() for p in params], [p.copy() for p in params]
        up[i][idx] += 1e-6
        down[i][idx] -= 1e-6
        numeric = (loss(up) - loss(down)) / 2e-6
        assert np.isclose(g[idx], numeric, atol=1e-4), f"{names[i]}: the gradient is wrong"
before, after = loss(params), loss(train(X, y, params))
print(f"Loss before {before:.3f}, after {after:.4f}")
assert after < 0.05, "check train"
print("All checks passed")
