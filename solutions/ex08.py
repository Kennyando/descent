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


# ---- tests: run this file to see your results ----
passed = total = 0


def case(call, want, note=""):
    """Run one test and show the call, the expected answer and yours."""
    global passed, total
    total += 1
    short = lambda v: str(v) if len(str(v)) < 300 else str(v)[:300] + " ..."
    try:
        got = eval(call, globals())
        ok = got is not None and np.shape(got) == np.shape(want) and np.allclose(got, want, atol=1e-3, equal_nan=True)
        why = f"      expected: {short(want)}\n      got:      {short(got)}"
        if got is None:
            why += "   (did you forget to return?)"
        elif np.shape(got) != np.shape(want):
            why += f"\n      shapes:   expected {np.shape(want)}, got {np.shape(got)}"
    except NotImplementedError:
        ok, why = False, "      not written yet"
    except Exception as e:
        ok, why = False, f"      error: {type(e).__name__}: {e}"
    passed += bool(ok)
    print("PASS " if ok else "FAIL ", call, f"  ({note})" if note else "")
    if not ok:
        print(why)


rng = np.random.default_rng(5)


def run_stopper(losses, patience):
    """Returns (epoch it stopped at or 0, best loss, saved weight). The weight equals the epoch number."""
    stopper, w = EarlyStopping(patience), np.zeros(1)
    for epoch, loss in enumerate(losses, start=1):
        w += 1  # changes w in place, like a real training loop
        if stopper.update(loss, w):
            return epoch, stopper.best_loss, stopper.best_weights[0]
    return 0, stopper.best_loss, stopper.best_weights[0]


case("[len(b) for b in batches(103, 20, rng)]", [20, 20, 20, 20, 20, 3], "the last batch is smaller")
case("[len(b) for b in batches(40, 20, rng)]", [20, 20], "no empty batch at the end")
case("sorted(np.concatenate(batches(12, 5, rng)))", list(range(12)), "each row exactly once")
case("np.array_equal(np.concatenate(batches(50, 10, rng)), np.arange(50))", False, "the order is shuffled")
case("run_stopper([0.9, 0.6, 0.5, 0.55, 0.6, 0.7], patience=2)", (5, 0.5, 3), "stops, and keeps epoch 3")
case("run_stopper([3, 2, 1], patience=2)", (0, 1, 3), "still improving, so never stops")
case("run_stopper([1, 2, 0.5, 2, 0.4], patience=2)", (0, 0.4, 5), "a new low resets the count")

# Add your own tests here, for example:
# case("run_stopper([1, 1, 1], patience=2)", (3, 1, 1))

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
