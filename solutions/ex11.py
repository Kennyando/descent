"""Exercise 11: the whole predictor, start to finish. Needs: numpy
The data is invented. Later you swap in your real videos."""
import numpy as np


# ---- PART 1: your turn. Five short functions ----
def split_rows(n):
    """Three slices for rows sorted oldest first: 70%, 15%, 15%."""
    # TODO: slice(0, a), slice(a, b), slice(b, n). Use round()
    a, b = round(n * 0.7), round(n * 0.85)  #SOL
    return slice(0, a), slice(a, b), slice(b, n)  #SOL


def scale(X_train, X):
    """Scale X with the TRAINING mean and std."""
    # TODO: the same idea as exercise 3
    return (X - X_train.mean(axis=0)) / X_train.std(axis=0)  #SOL


def mae(pred, Y):
    """Mean absolute error of each column, skipping missing (nan) targets."""
    # TODO: np.nanmean works like np.mean but ignores nan
    return np.nanmean(np.abs(pred - Y), axis=0)  #SOL


def output_signal(pred, Y):
    """Slope of the MSE for each prediction, and 0 where Y is missing."""
    # TODO: 1. known = ~np.isnan(Y)   (~ means "not")
    # 2. error = pred - Y, with 0 where it is not known (np.where)
    # 3. return 2 * error / how many are known
    known = ~np.isnan(Y)  #SOL
    error = np.where(known, pred - Y, 0)  #SOL
    return 2 * error / known.sum()  #SOL


def ridge_predict(X_train, Y_train, X_new, lam):
    """Fit one ridge model per column of Y and predict X_new."""
    out = np.zeros((len(X_new), Y_train.shape[1]))
    for j in range(Y_train.shape[1]):
        # TODO: keep only the rows where Y_train[:, j] is known,
        # then use ridge(...) from Part 2 and fill in out[:, j]
        known = ~np.isnan(Y_train[:, j])  #SOL
        w, b = ridge(X_train[known], Y_train[known, j], lam)  #SOL
        out[:, j] = X_new @ w + b  #SOL
    return out


# ---- PART 2: from earlier exercises, already done ----
def ridge(X, y, lam):  # exercise 3, for columns that may not average 0
    m, b = X.mean(axis=0), y.mean()
    A = (X - m).T @ (X - m) / len(X) + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, (X - m).T @ (y - b) / len(X))
    return w, b - m @ w


def forward(X, params):  # exercise 6
    W1, b1, W2, b2 = params
    Z = X @ W1 + b1
    H = np.maximum(0, Z)
    return Z, H, H @ W2 + b2


def train_mlp(X, Y, X_val, Y_val, hidden=16, lr=0.05, patience=30, seed=0):
    """Exercises 7 and 8: backprop, mini-batches and early stopping."""
    rng = np.random.default_rng(seed)
    k, m = X.shape[1], Y.shape[1]
    params = [rng.normal(0, 0.3, (k, hidden)), np.zeros(hidden),
              rng.normal(0, 0.3, (hidden, m)), np.zeros(m)]
    best, best_params, bad = np.inf, params, 0
    for epoch in range(400):
        order = rng.permutation(len(X))
        for i in range(0, len(X), 32):
            rows = order[i:i + 32]
            Z, H, pred = forward(X[rows], params)
            d_out = output_signal(pred, Y[rows])
            d_hid = (d_out @ params[2].T) * (Z > 0)
            grads = [X[rows].T @ d_hid, d_hid.sum(axis=0), H.T @ d_out, d_out.sum(axis=0)]
            params = [p - lr * g for p, g in zip(params, grads)]
        val = mae(forward(X_val, params)[2], Y_val).mean()
        if val < best:
            best, best_params, bad = val, params, 0
        else:
            bad += 1
            if bad == patience:
                break
    return best_params


def make_videos(n=1500, seed=0):
    """Invented videos, oldest first. Targets are log2(views / usual)."""
    rng = np.random.default_rng(seed)
    is_short = rng.integers(0, 2, n)
    evening = rng.integers(0, 2, n)
    title_words = rng.integers(2, 15, n)
    last_video = rng.normal(0, 1, n)  # how the channel's previous video did
    X = np.column_stack([is_short, evening, title_words, last_video]).astype(float)
    # Evenings help shorts but hurt long videos. Titles work best near 8 words
    score = np.where(is_short == evening, 0.9, -0.9) - 0.25 * np.abs(title_words - 8) + 0.4 * last_video + 0.9
    Y = np.column_stack([score * s + rng.normal(0, 0.6, n) for s in (0.7, 1.0, 1.2)])
    Y[-60:, 2] = np.nan  # the newest videos are not 7 days old yet
    Y[rng.random(n) < 0.1, 0] = np.nan  # some 1 hour readings were missed
    return X, Y


def report():
    """Compare the three models on the newest videos."""
    X, Y = make_videos()
    train, val, test = split_rows(len(X))
    Xt, Xv, Xs = (scale(X[train], X[part]) for part in (train, val, test))
    lams = [0.001, 0.01, 0.1, 1]
    errors = [mae(ridge_predict(Xt, Y[train], Xv, lam), Y[val]).mean() for lam in lams]
    lam = lams[int(np.argmin(errors))]  # chosen on validation, never on test
    results = {
        "always 0": mae(np.zeros(Y[test].shape), Y[test]),
        "ridge": mae(ridge_predict(Xt, Y[train], Xs, lam), Y[test]),
        "MLP": mae(forward(Xs, train_mlp(Xt, Y[train], Xv, Y[val]))[2], Y[test]),
    }
    print("Test error (lower is better)")
    print("model        1 h   24 h    7 d")
    for name, row in results.items():
        print(f"{name:9}", *(f"{v:6.2f}" for v in row))
    return results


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


nan = np.nan
Y1 = np.array([[1.0, nan], [3.0, 4.0]])
case("[(s.start, s.stop) for s in split_rows(20)]", [(0, 14), (14, 17), (17, 20)])
case("scale(np.array([[1.0], [3.0]]), np.array([[5.0]]))", [[3]], hint="use the mean and std of X_train")
case("mae(np.zeros((2, 2)), Y1)", [2, 4], hint="one answer per column, ignoring nan")
case("output_signal(np.zeros((2, 2)), Y1)", [[-2 / 3, 0], [-2, -8 / 3]], hint="3 targets are known here, so divide by 3")
case("ridge_predict(np.array([[-1.0], [0.0], [1.0]]), np.array([[1.0, 2.0], [nan, 4.0], [5.0, 6.0]]), np.array([[2.0]]), 0)",
     [[7, 8]], "column 0 has a missing row", hint="use the same known rows for X and Y")

try:
    results = report()
except NotImplementedError:
    print("The model comparison appears once all five functions are written.")
except Exception as e:
    print(f"The model comparison did not run yet: {type(e).__name__}: {e}")
else:
    case("results['ridge'].mean()", results["always 0"].mean(), "ridge beats always 0", below=True)
    case("results['MLP'].mean()", results["ridge"].mean(), "the MLP beats ridge on this data", below=True)

# Add your own tests here, for example:
# case("mae(Y1, Y1)", [0, 0])

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
