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
case("trained_mse() < linear_mse / 2", True, "easily beats linear regression")

# Add your own tests here, for example:
# case("make_model(2, 3)(torch.ones(1, 2)).shape", (1, 1))

print("All checks passed" if passed == total else f"{passed} of {total} tests passed")
