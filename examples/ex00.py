"""Worked example: ten one-liners on daily temperatures."""
import numpy as np

temps = np.array([30, 25, 28, 33, 21])
T = np.array([[20.0, 5.0],
              [10.0, 8.0],
              [40.0, 2.0]])  # 3 days, 2 columns: rain (mm), sun (h)

# Maths applies to every element, so no loop is needed
print(temps - 5)               # → [25 20 23 28 16]

# A summary of the whole array
print(temps.max())             # → 33

# Slice: from position 3 to the end
print(temps[3:])               # → [33 21]

# Filter: the comparison picks which elements to keep
print(temps[temps < 29])       # → [25 28 21]

# Position (not value) of the largest number
print(np.argmax(temps))        # → 3

# axis=0 gives one answer per column
print(T.max(axis=0))           # → [40.  8.]

# Broadcasting: divide every row by the column maximums
print((T / T.max(axis=0))[0])  # → [0.5   0.625]

# @ : for each row, multiply by the weights and add up
# First row: 20*0.1 + 5*1 = 7
print(T @ np.array([0.1, 1]))  # → [7. 9. 6.]

# shape is (rows, columns), so shape[0] is the number of rows
print(np.ones(T.shape[0]))     # → [1. 1. 1.]

# Compare each element with a limit: nothing goes above 28
print(np.minimum(28, temps))   # → [28 25 28 28 21]
