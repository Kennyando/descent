"""Warm-up: the NumPy you need for the other exercises. Needs: numpy
Each answer is one short line."""
import numpy as np


def q1(views):
    """Every number in views, doubled."""
    raise NotImplementedError("delete this line")


def q2(views):
    """The average of views."""
    raise NotImplementedError("delete this line")


def q3(views):
    """The first three numbers. Use a slice."""
    raise NotImplementedError("delete this line")


def q4(views):
    """Only the views above 200. Put a comparison inside [ ]."""
    raise NotImplementedError("delete this line")


def q5(views):
    """The POSITION of the smallest number."""
    raise NotImplementedError("delete this line")


def q6(X):
    """The mean of each COLUMN of X."""
    raise NotImplementedError("delete this line")


def q7(X):
    """X scaled: subtract each column's mean, then divide by each column's std."""
    raise NotImplementedError("delete this line")


def q8(X, w):
    """One prediction per row: X matrix-multiplied by w."""
    raise NotImplementedError("delete this line")


def q9(X):
    """An array of zeros, with one entry per column of X. Use X.shape."""
    raise NotImplementedError("delete this line")


def q10(v):
    """v with every negative number replaced by 0. Use np.maximum."""
    raise NotImplementedError("delete this line")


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


views = np.array([100, 400, 250, 50])
X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 60.0]])  # 3 videos, 2 features
case("q1(views)", [200, 800, 500, 100])
case("q2(views)", 200)
case("q3(views)", [100, 400, 250], hint="a slice leaves out its end")
case("q4(views)", [400, 250], hint="views > 200 is only True/False. Use it inside views[ ]")
case("q5(views)", 3, hint="the position, counting from 0, not the value")
case("q6(X)", [2, 30], hint="one answer per column needs axis=0")
case("q7(X)", [[-1.2247, -0.9258], [0, -0.4629], [1.2247, 1.3887]], hint="brackets: (X - means) / stds")
case("q8(X, np.array([2, 0.5]))", [7, 14, 36], hint="@, not *")
case("q9(X)", [0, 0], hint="X.shape is (rows, columns)")
case("q10(np.array([-2, 0, 3]))", [0, 0, 3])

# Add your own tests here, for example:
# case("q3(np.array([9, 8, 7, 6, 5]))", [9, 8, 7])

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
