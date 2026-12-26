"""Exercise 6: a two-layer network, forward pass only. Needs: numpy"""
import numpy as np


def relu(z):
    # TODO
    raise NotImplementedError("write your code here, then delete this line")


def init(n_in, n_hidden, n_out, rng):
    """Small random weights and zero biases, in the order W1, b1, W2, b2."""
    # TODO: use rng.normal(0, 0.1, shape) and np.zeros(size)
    raise NotImplementedError("write your code here, then delete this line")


def forward(X, params):
    W1, b1, W2, b2 = params
    # TODO: hidden layer with ReLU, then an output layer with no activation
    raise NotImplementedError("write your code here, then delete this line")


def count_params(params):
    """Total number of weights and biases."""
    # TODO: every array has a .size
    raise NotImplementedError("write your code here, then delete this line")


# ---- checks: do not edit below ----
assert np.allclose(relu(np.array([-1, 0, 2])), [0, 0, 2]), "check relu"
params = init(4, 8, 1, np.random.default_rng(3))
assert [p.shape for p in params] == [(4, 8), (8,), (8, 1), (1,)], "check the shapes in init"
assert forward(np.ones((32, 4)), params).shape == (32, 1), "check the output shape"
assert count_params(params) == 49, "check count_params"
# These weights solve XOR, which no linear model can do
xor = (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0]), np.array([[1.0], [-2.0]]), np.zeros(1))
out = forward(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), xor)
assert np.allclose(out.ravel(), [0, 1, 1, 0]), "check forward"
print("All checks passed")
