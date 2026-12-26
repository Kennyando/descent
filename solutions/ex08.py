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
import traceback

passed = total = 0
last_error = ""
HELP = {  # plain words for common error messages
    "core dimension": "the shapes around an @ do not fit. Print both shapes. Does one need .T?",
    "broadcast": "two arrays have shapes that do not fit together. Print both shapes",
    "inhomogeneous": "items of different lengths were mixed, such as a (w, b) pair. Unpack it first: w, b = ...",
    "UnboundLocalError": "used before it had a value. Inside a class, did you forget self. ?",
    "unpack": "a function returned a different number of things than you expected",
}


def case(call, want, note="", hint="", below=False):
    """Run one test. With below=True, the answer must be less than `want`."""
    global passed, total, last_error
    total += 1
    lines, ok = [], False
    short = lambda v: str(v) if len(str(v)) < 300 else str(v)[:300] + " ..."
    try:
        got = eval(call, globals())
        if got is None:
            lines = ["got: None. Did you forget to return?"]
        else:
            ok = got < want if below else np.shape(got) == np.shape(want) and np.allclose(got, want, atol=1e-3, equal_nan=True)
            lines = [f"expected: {'less than ' if below else ''}{short(want)}", f"got:      {short(got)}"]
            if not below and np.shape(got) != np.shape(want):
                lines.append(f"shapes:   expected {np.shape(want)}, got {np.shape(got)}")
            if hint:
                lines.append(f"hint:     {hint}")
    except NotImplementedError:
        lines = ["reached the placeholder. Write your code, then delete the raise line"]
    except Exception as e:
        here = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == case.__code__.co_filename and f.name != "case"]
        error = f"{type(e).__name__}: {e}"
        lines = [f"line {here[-1].lineno}:  {here[-1].line}"] if here else []
        lines += [error] + [f"hint: {text}" for key, text in HELP.items() if key in error]
        if str(lines) == last_error:
            lines = ["same error as above"]
        else:
            last_error = str(lines)
    passed += bool(ok)
    print("PASS " if ok else "FAIL ", call, f"  ({note})" if note else "")
    if not ok:
        print("\n".join("      " + line for line in lines))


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
LOSSES = [0.9, 0.6, 0.5, 0.55, 0.6, 0.7]
case("run_stopper(LOSSES, patience=2)[0]", 5, "the epoch it stopped at")
case("run_stopper(LOSSES, patience=2)[1]", 0.5, "the best loss")
case("run_stopper(LOSSES, patience=2)[2]", 3, "the saved weight should be from epoch 3", hint="did you save weights.copy()?")
case("run_stopper([3, 2, 1], patience=2)", (0, 1, 3), "still improving, so never stops")
case("run_stopper([1, 2, 0.5, 2, 0.4], patience=2)", (0, 0.4, 5), "a new low resets the count")

# Add your own tests here, for example:
# case("run_stopper([1, 1, 1], patience=2)", (3, 1, 1))

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
