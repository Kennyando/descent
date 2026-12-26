"""Warm-up: the NumPy you need for the other exercises. Needs: numpy
Each answer is one short line. Replace each ... with your code."""
import numpy as np

views = np.array([100, 400, 250, 50])
X = np.array([[1.0, 10.0],
              [2.0, 20.0],
              [3.0, 60.0]])  # 3 rows (videos), 2 columns (features)

# 1. Every number in views, doubled
a1 = views * 2  #SOL

# 2. The average of views
a2 = views.mean()  #SOL

# 3. The first three numbers of views, using a slice
a3 = views[:3]  #SOL

# 4. Only the views above 200, using a comparison inside [ ]
a4 = views[views > 200]  #SOL

# 5. The position of the smallest number in views
a5 = np.argmin(views)  #SOL

# 6. The mean of each COLUMN of X
a6 = X.mean(axis=0)  #SOL

# 7. X scaled: subtract each column's mean, then divide by each column's std
a7 = (X - X.mean(axis=0)) / X.std(axis=0)  #SOL

# 8. One prediction per row: X matrix-multiplied by the weights [2, 0.5]
a8 = X @ np.array([2, 0.5])  #SOL

# 9. An array of zeros with one entry per column of X. Use X.shape
a9 = np.zeros(X.shape[1])  #SOL

# 10. The numbers -2, 0 and 3 with negatives replaced by 0. Use np.maximum
a10 = np.maximum(0, np.array([-2, 0, 3]))  #SOL


# ---- checks: do not edit below ----
expected = [[200, 800, 500, 100], 200, [100, 400, 250], [400, 250], 3, [2, 30],
            [[-1.2247, -0.9258], [0, -0.4629], [1.2247, 1.3887]], [7, 14, 36], [0, 0], [0, 0, 3]]
score = 0
for i, want in enumerate(expected, start=1):
    got = globals()[f"a{i}"]
    if got is ...:
        print(f"{i}. not answered yet")
    elif np.shape(got) == np.shape(want) and np.allclose(got, want, atol=1e-3):
        score += 1
    else:
        print(f"{i}. not right yet. You have:\n{got}")
print("All checks passed" if score == 10 else f"{score} of 10 correct")
