"""Exercise 7: backpropagation, one small step at a time. Needs: numpy
Shapes: n rows, k inputs, h hidden units, 1 output."""
import numpy as np


def forward(X, params):  # already done for you
    W1, b1, W2, b2 = params
    Z = X @ W1 + b1
    H = np.maximum(0, Z)
    return Z, H, H @ W2 + b2


def output_signal(y_hat, y):
    """Slope of the MSE for each prediction. Shape (n, 1)."""
    # TODO: 2 * error / number of rows
    return 2 * (y_hat - y) / len(y)  #SOL


def layer_grads(inputs, signal):
    """Gradients (gW, gb) for ANY layer, from its inputs and the signal
    coming back to it. gW is (inputs, units) and gb is (units,)."""
    # TODO: gW = inputs, transposed, @ signal
    # gb = the signal added up over the rows
    return inputs.T @ signal, signal.sum(axis=0)  #SOL


def hidden_signal(d_out, W2, Z):
    """Pass the signal back to the hidden layer. Shape (n, h)."""
    # TODO: share d_out between the units using W2 (transposed),
    # then keep it only where Z > 0. Put brackets around (Z > 0)
    return (d_out @ W2.T) * (Z > 0)  #SOL


def backward(X, y, params):  # already done: it joins your pieces
    W1, b1, W2, b2 = params
    Z, H, y_hat = forward(X, params)
    d_out = output_signal(y_hat, y)
    gW2, gb2 = layer_grads(H, d_out)
    gW1, gb1 = layer_grads(X, hidden_signal(d_out, W2, Z))
    return [gW1, gb1, gW2, gb2]


def train(X, y, params, lr=0.05, steps=3000):
    """Return the trained list of parameters."""
    for _ in range(steps):
        # TODO: get the gradients, then build a NEW params list,
        # with each array moved against its gradient (see zip)
        grads = backward(X, y, params)  #SOL
        params = [p - lr * g for p, g in zip(params, grads)]  #SOL
    return params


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


H3 = np.array([[1.0, 2.0], [3.0, 0.0]])
s3 = np.array([[1.0], [-2.0]])
case("output_signal(np.array([[3.0], [1.0]]), np.array([[1.0], [2.0]]))", [[2], [-1]])
case("len(layer_grads(H3, s3))", 2, hint="return two things: gW, gb")
case("layer_grads(H3, s3)[0]", [[-5], [2]], "gW, one number per weight")
case("layer_grads(H3, s3)[1]", [-1], "gb", hint="add up over the rows: axis=0")
case("hidden_signal(s3, np.array([[2.0], [1.0]]), np.array([[1.0, -1.0], [4.0, 5.0]]))", [[2, 0], [-4, -2]],
     hint="the second unit is off in row 1, so its signal there is 0")

rng = np.random.default_rng(4)
X = rng.uniform(-2, 2, (80, 1))
y = np.sin(2 * X)
start = [rng.normal(0, 0.5, (1, 16)), rng.normal(0, 0.5, 16), rng.normal(0, 0.5, (16, 1)), np.zeros(1)]


def fresh():
    """A new copy each time, so one test cannot affect the next."""
    return [p.copy() for p in start]


def loss(params):
    return np.mean((forward(X, params)[2] - y) ** 2)


def numeric(i):
    """The gradient of parameter i, found by nudging one number at a time."""
    g = np.zeros(start[i].shape)
    for idx in np.ndindex(g.shape):
        up, down = fresh(), fresh()
        up[i][idx] += 1e-6
        down[i][idx] -= 1e-6
        g[idx] = (loss(up) - loss(down)) / 2e-6
    return g


case("backward(X, y, fresh())[2]", numeric(2), "W2, against the nudging method")
case("backward(X, y, fresh())[0]", numeric(0), "W1, against the nudging method")
case("loss(train(X, y, fresh(), steps=1))", loss(start), "loss after one step", below=True,
     hint="same loss: did you store the new arrays in params? Higher loss: check the minus sign")
case("loss(train(X, y, fresh()))", 0.05, "loss after 3000 steps", below=True)

# Add your own tests here, for example:
# case("len(train(X, y, fresh(), steps=1))", 4)

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
