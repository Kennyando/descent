"""Worked example: min-max scaling, solving equations,
and choosing a curve's degree on validation data."""
import numpy as np

# 1. Learn the scaling from the training rows only,
#    then apply the SAME numbers to the validation rows
train = np.array([[10.0, 1.0], [20.0, 3.0], [30.0, 5.0]])
val = np.array([[40.0, 2.0]])
low, high = train.min(axis=0), train.max(axis=0)
print((train - low) / (high - low))  # → [[0. 0.] [0.5 0.5] [1. 1.]]
print((val - low) / (high - low))    # → [[1.5 0.25]]
# 1.5 is above 1, and that is fine: 40 was never in training

# 2. Solve  2a + b = 5  and  a + 3b = 10
A = np.array([[2.0, 1.0], [1.0, 3.0]])
c = np.array([5.0, 10.0])
print(np.linalg.solve(A, c))  # → [1. 3.]

# Adding a number to the diagonal only, using eye
print(A + 10 * np.eye(2))  # → [[12. 1.] [ 1. 13.]]

# 3. Try several settings and keep the best one on validation
rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 40)
y = x**2 + rng.normal(0, 0.1, 40)
x_train, y_train = x[::2], y[::2]    # every second point
x_val, y_val = x[1::2], y[1::2]      # the ones in between

degrees = [1, 2, 9]
scores = []
for d in degrees:
    curve = np.polyfit(x_train, y_train, d)     # fit on training
    guess = np.polyval(curve, x_val)            # predict validation
    scores.append(np.mean(np.abs(guess - y_val)))
print(degrees[np.argmin(scores)])  # → 2
