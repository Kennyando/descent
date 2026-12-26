"""Worked example: a bakery predicts tomorrow's sales.
Two targets (bread, cakes), and some days were not recorded."""
import numpy as np

nan = np.nan
# One row per day, oldest first. Columns: bread, cakes
Y = np.array([[10.0, 4.0], [12.0, nan], [11.0, 6.0], [nan, 5.0]])

# 1. nan spreads: one missing value ruins a normal mean
print(Y.mean(axis=0))               # → [nan nan]
print(np.nanmean(Y, axis=0))        # → [11.  5.]
print(np.nanmax(Y, axis=0))         # → [12.  6.]

# 2. ~ flips True and False: True where a value is known
known = ~np.isnan(Y)
print(known.sum(axis=0))            # → [3 3]

# 3. np.where(condition, if True, if False), here to
#    treat unknown days as "no change from 10"
change = np.where(known, Y - 10, 0)
print(change[1])                    # → [2. 0.]

# 4. A different model per column, each using its own known rows
day = np.arange(4)
for j in range(2):
    ok = known[:, j]
    slope, start = np.polyfit(day[ok], Y[ok, j], 1)
    print(round(slope * 4 + start, 2))   # → 12.5
    # the second time round it prints       # → 6.0

# 5. slice(a, b) is a slice you can store in a variable
early, late = slice(0, 3), slice(3, 4)
print(Y[early].shape, Y[late].shape)  # → (3, 2) (1, 2)

# 6. Always compare with a simple guess.
#    Is "same as the day before" better than "always 10"?
bread = np.array([10.0, 12.0, 11.0, 13.0])
print(np.abs(bread[1:] - bread[:-1]).mean().round(2))  # → 1.67
print(np.abs(bread[1:] - 10).mean())                   # → 2.0
