"""Worked example: the cost of cafe orders.
Same tools as the exercise: @, np.mean, np.column_stack, lstsq."""
import numpy as np

# Each row is an order: [coffees, cakes]
orders = np.array([[2, 1], [0, 3], [1, 1]])
prices = np.array([4.0, 5.0])


def total(orders, prices, discount):
    # (3, 2) @ (2,) gives (3,): one total per order
    return orders @ prices - discount


print(total(orders, prices, 1))  # → [12. 14.  8.]


def mean_abs_error(guess, actual):
    # work on whole arrays first, then average
    return np.mean(np.abs(guess - actual))


print(mean_abs_error(np.array([10, 20]), np.array([12, 19])))  # → 1.5

# Least squares: find a and c in y = a*x + c*x**2
x = np.array([1.0, 2.0, 3.0, 4.0])
y = 3 * x + 0.5 * x**2

# One column per thing we want a coefficient for
A = np.column_stack([x, x**2])
print(A.shape)  # → (4, 2)

# lstsq returns several things. [0] is the coefficients,
# in the same order as the columns of A
coef = np.linalg.lstsq(A, y, rcond=None)[0]
print(coef.round(3))  # → [3.  0.5]

# Splitting an array: all but the last item, and the last
print(coef[:-1].round(3), coef[-1].round(3))  # → [3.] 0.5
