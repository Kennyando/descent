"""Worked example: one layer, with a leaky ReLU.
The exercise uses plain ReLU and stacks two layers."""
import numpy as np


def leaky_relu(z):
    # np.where(condition, value if True, value if False)
    return np.where(z > 0, z, 0.1 * z)


print(leaky_relu(np.array([-10.0, 0.0, 5.0])))  # → [-1.  0.  5.]


def make_layer(n_in, n_out, rng):
    # one row per input, one column per unit in this layer
    W = rng.uniform(-1, 1, (n_in, n_out))
    b = np.ones(n_out)  # one bias per unit
    return W, b


W, b = make_layer(3, 2, np.random.default_rng(0))
print(W.shape, b.shape)  # → (3, 2) (2,)

# Small numbers you can check by hand: 2 rows, 2 inputs
X = np.array([[1.0, 2.0], [3.0, 0.0]])
W = np.array([[1.0, -1.0], [2.0, 0.0]])
b = np.array([0.5, 0.0])

Z = X @ W + b
# row 1, unit 1: 1*1 + 2*2 + 0.5 = 5.5
# row 1, unit 2: 1*(-1) + 2*0 + 0 = -1
print(Z)              # → [[ 5.5 -1. ] [ 3.5 -3. ]]
print(leaky_relu(Z))  # → [[ 5.5 -0.1] [ 3.5 -0.3]]

# To stack layers, the output of one becomes the input of the
# next, so its number of columns must match the next W's rows.

# .size counts every number in an array: 4 weights and 2 biases
print(W.size + b.size)  # → 6
