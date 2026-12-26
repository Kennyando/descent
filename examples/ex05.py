"""Worked example: a neuron with a different activation, tanh.
tanh squeezes any number into -1 to 1. The labels are -1 or 1."""
import numpy as np


def tanh(z):
    # np.exp works on every element. Mind the brackets
    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))


print(tanh(np.array([-2.0, 0.0, 2.0])).round(3))  # → [-0.964  0.     0.964]


def log_ratio_loss(guess, actual):
    # clip first, so log(0) can never happen
    guess = np.clip(guess, 1e-9, None)
    return np.mean((np.log(guess) - np.log(actual)) ** 2)


print(log_ratio_loss(np.array([1.0, 2.0]), np.array([1.0, 1.0])).round(3))  # → 0.24

# Train on one feature, without a bias
x = np.array([-2.0, -1.0, 1.0, 3.0])
y = np.array([-1.0, -1.0, 1.0, 1.0])
w = 0.0
for _ in range(200):
    a = tanh(w * x)                 # the neuron's output
    dz = 2 * (a - y) * (1 - a**2)   # loss slope * tanh slope
    w = w - 0.5 * np.mean(dz * x)   # x is what w is multiplied by
print(np.sign(tanh(w * x)))  # → [-1. -1.  1.  1.]

# With sigmoid and cross-entropy, that dz line gets much
# simpler: the lesson gives you the short version.
# With several features, dz * x and the mean become X.T @ dz / n
