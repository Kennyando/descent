"""Worked example: temperatures, shop sales and house prices.
Same tools as the exercise: interp, a loop over the past, argsort."""
import numpy as np

# 1. Read a value between two known points
hours = np.array([6, 12, 18])
temps = np.array([20, 32, 26])


def temp_at(hour):
    # outside the readings we do not know, so say so
    if hour < hours[0] or hour > hours[-1]:
        return np.nan
    return float(np.interp(hour, hours, temps))


print(temp_at(9))   # → 26.0
print(temp_at(23))  # → nan

# np.r_ joins numbers and arrays into one array
print(np.r_[hours, 24])  # → [ 6 12 18 24]

# 2. Compare each day with the BEST day before it
sales = np.array([10.0, 40.0, 20.0, 80.0])
change = np.full(len(sales), np.nan)   # start with all missing
for i in range(1, len(sales)):
    past = sales[:i]                   # stops before i
    change[i] = sales[i] - past.max()
print(change)  # → [ nan  30. -20.  40.]

# Logs turn ratios into steps: 100 times bigger is 2 steps of 10
print(np.log10(np.array([1, 100, 0.1])))  # → [ 0.  2. -1.]

# 3. Sort by one thing, then cut into groups
prices = np.array([500, 200, 900, 300])
order = np.argsort(prices)      # positions, cheapest first
print(order)                    # → [1 3 0 2]
cut = round(len(order) * 0.5)
cheap, costly = order[:cut], order[cut:]
print(prices[cheap], prices[costly])  # → [200 300] [500 900]
