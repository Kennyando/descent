"""Exercise 6: a two-layer network, forward pass only. Needs: numpy"""
import numpy as np


def relu(z):
    # TODO
    raise NotImplementedError("write your code here, then delete this line")


def init(n_in, n_hidden, n_out, rng):
    """Small random weights and zero biases, in the order W1, b1, W2, b2."""
    # TODO: use rng.normal(0, 0.1, shape) and np.zeros(size)
    raise NotImplementedError("write your code here, then delete this line")


def forward(X, params):
    W1, b1, W2, b2 = params
    # TODO: hidden layer with ReLU, then an output layer with no activation
    raise NotImplementedError("write your code here, then delete this line")


def count_params(params):
    """Total number of weights and biases."""
    # TODO: every array has a .size
    raise NotImplementedError("write your code here, then delete this line")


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


rng = np.random.default_rng(3)
# These weights solve XOR, which no linear model can do
xor = (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0]), np.array([[1.0], [-2.0]]), np.zeros(1))
case("relu(np.array([-1, 0, 2]))", [0, 0, 2])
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
