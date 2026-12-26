"""Exercise 7: backpropagation from scratch. Needs: numpy"""
import numpy as np


def forward(X, params):
    W1, b1, W2, b2 = params
    Z = X @ W1 + b1
    H = np.maximum(0, Z)
    return Z, H, H @ W2 + b2


def backward(X, y, params):
    """Gradients of the MSE, in the same order as params."""
    W1, b1, W2, b2 = params
    Z, H, y_hat = forward(X, params)
    n = len(X)
    # TODO: try it from memory before you look back at the lesson
    d_out = 2 * (y_hat - y) / n  #SOL
    d_hid = (d_out @ W2.T) * (Z > 0)  #SOL
    return X.T @ d_hid, d_hid.sum(axis=0), H.T @ d_out, d_out.sum(axis=0)  #SOL


def train(X, y, params, lr=0.05, steps=3000):
    for _ in range(steps):
        # TODO: update every array in params
        grads = backward(X, y, params)  #SOL
        params = [p - lr * g for p, g in zip(params, grads)]  #SOL
    return params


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


rng = np.random.default_rng(4)
X = rng.uniform(-2, 2, (80, 1))
y = np.sin(2 * X)
params = [rng.normal(0, 0.5, (1, 16)), rng.normal(0, 0.5, 16), rng.normal(0, 0.5, (16, 1)), np.zeros(1)]


def loss(ps):
    return np.mean((forward(X, ps)[2] - y) ** 2)


def numeric(i):
    """The gradient of params[i], found by nudging one number at a time."""
    g = np.zeros(params[i].shape)
    for idx in np.ndindex(g.shape):
        up, down = [p.copy() for p in params], [p.copy() for p in params]
        up[i][idx] += 1e-6
        down[i][idx] -= 1e-6
        g[idx] = (loss(up) - loss(down)) / 2e-6
    return g


case("backward(X, y, params)[3]", numeric(3), "b2, the easiest one, so start here")
case("backward(X, y, params)[2]", numeric(2), "W2")
case("backward(X, y, params)[1]", numeric(1), "b1")
case("backward(X, y, params)[0]", numeric(0), "W1")
case("loss(train(X, y, params, steps=1)) < loss(params)", True, "one step lowers the loss")
case("loss(train(X, y, params)) < 0.05", True, "learns the curve")

# Add your own tests here, for example:
# case("len(train(X, y, params, steps=1))", 4)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
