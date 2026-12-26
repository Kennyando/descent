"""Worked example: shuffling, slicing in steps, and a class
that remembers the best result so far."""
import numpy as np

# 1. permutation gives shuffled POSITIONS.
#    Use them to pick items in that order
rng = np.random.default_rng(1)
names = np.array(["Ana", "Ben", "Cy", "Dee"])
order = rng.permutation(4)
print(sorted(order.tolist()))        # → [0, 1, 2, 3]
print(len(set(names[order])))        # → 4

# 2. range(start, stop, step) with slices: weekly totals
days = np.arange(1, 11)              # ten days of sales: 1 to 10
print([int(days[i:i + 7].sum()) for i in range(0, 10, 7)])  # → [28, 27]
# The second week has only 3 days. The slice just stops early


# 3. A class keeps its values between calls, in self
class HighScore:
    def __init__(self):
        self.best = float("-inf")    # anything beats this
        self.board = None
        self.games = 0

    def add(self, score, board):
        self.games += 1
        if score > self.best:
            self.best = score
            self.board = board.copy()   # a snapshot
        return self.games >= 3          # True after 3 games


tracker = HighScore()
board = np.zeros(2)
for score in [5, 9, 7]:
    board += 1                          # changes board in place
    finished = tracker.add(score, board)
print(tracker.best, tracker.board, finished)  # → 9 [2. 2.] True
# Without .copy(), the saved board would have become [3. 3.]
