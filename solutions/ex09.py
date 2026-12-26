"""Exercise 9: the same network in PyTorch. Laptop only. Needs: torch"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)


def make_model(n_in, n_hidden):
    """Linear, ReLU, Linear, with one output."""
    # TODO: use nn.Sequential
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 1))  #SOL


def train(model, loader, epochs=60, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            # TODO: the four steps
            opt.zero_grad()  #SOL
            loss = loss_fn(model(xb), yb)  #SOL
            loss.backward()  #SOL
            opt.step()  #SOL


def evaluate(model, X, y):
    """MSE as a plain number, without recording gradients."""
    # TODO: use model.eval(), torch.no_grad() and .item()
    model.eval()  #SOL
    with torch.no_grad():  #SOL
        return nn.functional.mse_loss(model(X), y).item()  #SOL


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


import numpy as np

X = torch.randn(600, 4)
y = (X[:, 0] * X[:, 1] + X[:, 2].abs()).unsqueeze(1)  # an interaction and a bend
ones = torch.ones(600, 1)
line = torch.linalg.lstsq(torch.cat([X, ones], 1)[:500], y[:500]).solution
linear_mse = ((torch.cat([X, ones], 1)[500:] @ line - y[500:]) ** 2).mean().item()


def trained_mse():
    model = make_model(4, 32)
    train(model, DataLoader(TensorDataset(X[:500], y[:500]), batch_size=32, shuffle=True))
    return evaluate(model, X[500:], y[500:])


case("make_model(4, 32)(X[:5]).shape", (5, 1))
case("sum(p.numel() for p in make_model(4, 32).parameters())", 193)
case("evaluate(nn.Identity(), torch.tensor([[1.0], [2.0]]), torch.tensor([[1.0], [4.0]]))", 2.0)
case("isinstance(evaluate(make_model(4, 32), X, y), float)", True, "a plain number, not a tensor")
case("trained_mse()", linear_mse / 2, "easily beats linear regression", below=True)

# Add your own tests here, for example:
# case("make_model(2, 3)(torch.ones(1, 2)).shape", (1, 1))

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
