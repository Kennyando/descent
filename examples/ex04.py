"""Worked example: gradient descent with ONE weight.
Model: y_hat = w * x**2 (no bias). The exercise has many
weights and a bias, but the loop works the same way."""
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = 4 * x**2  # so the right answer is w = 4


def gradient(w):
    e = w * x**2 - y           # error for every row
    # the slope of e**2 is 2 * e, then multiply by
    # whatever w is multiplied by, which is x**2
    return np.mean(2 * e * x**2)


print(round(gradient(0.0), 2))  # → -261.33
# Negative, so raising w lowers the loss. That makes sense: 0 < 4

# Always check a gradient by nudging w a tiny bit
loss = lambda w: np.mean((w * x**2 - y) ** 2)
h = 1e-5
print(round((loss(h) - loss(-h)) / (2 * h), 2))  # → -261.33

w = 0.0
for step in range(50):
    g = gradient(w)      # 1. find the slope here
    w = w - 0.01 * g     # 2. step the opposite way
print(round(w, 3))  # → 4.0

# If you had two parameters, you would find BOTH gradients
# first, and only then update both.
