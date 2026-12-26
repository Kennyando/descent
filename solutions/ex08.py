"""Exercise 8: mini-batches and early stopping. Needs: numpy"""
import numpy as np


def batches(n, size, rng):
    """Return a list of index arrays covering 0..n-1 once, in random order."""
    # TODO: rng.permutation(n) shuffles, then slice it into pieces
    order = rng.permutation(n)  #SOL
    return [order[i:i + size] for i in range(0, n, size)]  #SOL


class EarlyStopping:
    """Remember the best weights and say when to stop."""

    def __init__(self, patience):
        self.patience = patience
        self.best_loss = float("inf")
        self.best_weights = None
        self.bad_epochs = 0

    def update(self, val_loss, weights):
        """Call once per epoch. Return True when training should stop."""
        # TODO: on a new low, save the loss and a COPY of the weights and reset bad_epochs.
        # Otherwise add 1 to bad_epochs. Stop when it reaches the patience.
        if val_loss < self.best_loss:  #SOL
            self.best_loss = val_loss  #SOL
            self.best_weights = weights.copy()  #SOL
            self.bad_epochs = 0  #SOL
        else:  #SOL
            self.bad_epochs += 1  #SOL
        return self.bad_epochs >= self.patience  #SOL


# ---- checks: do not edit below ----
rng = np.random.default_rng(5)
bs = batches(103, 20, rng)
assert [len(b) for b in bs] == [20, 20, 20, 20, 20, 3], "check the batch sizes"
assert sorted(np.concatenate(bs)) == list(range(103)), "each row should appear exactly once"
stopper, w, stopped = EarlyStopping(patience=2), np.zeros(1), None
for epoch, loss in enumerate([0.9, 0.6, 0.5, 0.55, 0.6, 0.7], start=1):
    w += 1  # changes w in place, like a real training loop
    if stopper.update(loss, w):
        stopped = epoch
        break
assert stopped == 5, "it should stop at epoch 5"
assert stopper.best_loss == 0.5 and stopper.best_weights[0] == 3, "keep a copy of the epoch 3 weights"

X = rng.normal(size=(120, 15))
y = X[:, 0] + rng.normal(0, 1, 120)
Xt, yt, Xv, yv = X[:80], y[:80], X[80:], y[80:]
w, stopper = np.zeros(15), EarlyStopping(patience=10)
for epoch in range(2000):
    for i in batches(80, 8, rng):
        w -= 0.01 * 2 / len(i) * Xt[i].T @ (Xt[i] @ w - yt[i])
    if stopper.update(np.mean((Xv @ w - yv) ** 2), w):
        break
print(f"Stopped after epoch {epoch + 1}, best validation loss {stopper.best_loss:.3f}")
assert epoch < 1999, "early stopping never fired"
print("All checks passed")
