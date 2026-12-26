"""Exercise 6: a two-layer network, forward pass only. Needs: numpy"""
import numpy as np


def relu(z):
    # TODO
    return np.maximum(0, z)  #SOL


def init(n_in, n_hidden, n_out, rng):
    """Small random weights and zero biases, in the order W1, b1, W2, b2."""
    # TODO: use rng.normal(0, 0.1, shape) and np.zeros(size)
    W1 = rng.normal(0, 0.1, (n_in, n_hidden))  #SOL
    W2 = rng.normal(0, 0.1, (n_hidden, n_out))  #SOL
    return W1, np.zeros(n_hidden), W2, np.zeros(n_out)  #SOL


def forward(X, params):
    W1, b1, W2, b2 = params
    # TODO: hidden layer with ReLU, then an output layer with no activation
    return relu(X @ W1 + b1) @ W2 + b2  #SOL


def count_params(params):
    """Total number of weights and biases."""
    # TODO: every array has a .size
    return sum(p.size for p in params)  #SOL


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


rng = np.random.default_rng(3)
# These weights solve XOR, which no linear model can do
xor = (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0]), np.array([[1.0], [-2.0]]), np.zeros(1))
case("relu(np.array([-1, 0, 2]))", [0, 0, 2], hint="np.maximum, not np.max")
case("init(4, 8, 1, rng)[0].shape", (4, 8), "W1")
case("init(4, 8, 1, rng)[1]", [0] * 8, "b1")
case("init(4, 8, 1, rng)[2].shape", (8, 1), "W2")
case("init(4, 8, 1, rng)[3]", [0], "b2")
case("abs(init(50, 50, 1, rng)[0].std() - 0.1) < 0.01", True, "random weights with sd 0.1")
case("forward(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), xor)", [[0], [1], [1], [0]], "XOR")
case("forward(np.ones((32, 2)), xor).shape", (32, 1))
case("count_params(xor)", 9)

# Add your own tests here, for example:
# case("relu(np.array([[-5, 5]]))", [[0, 5]])

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
