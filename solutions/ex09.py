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


# ---- checks: do not edit below ----
X = torch.randn(600, 4)
y = (X[:, 0] * X[:, 1] + X[:, 2].abs()).unsqueeze(1)  # an interaction and a bend
model = make_model(4, 32)
assert sum(p.numel() for p in model.parameters()) == 4 * 32 + 32 + 32 + 1, "check make_model"
before = evaluate(model, X[500:], y[500:])
assert isinstance(before, float), "evaluate should return a plain number"
train(model, DataLoader(TensorDataset(X[:500], y[:500]), batch_size=32, shuffle=True))
after = evaluate(model, X[500:], y[500:])
linear = torch.linalg.lstsq(torch.cat([X[:500], torch.ones(500, 1)], 1), y[:500]).solution
base = ((torch.cat([X[500:], torch.ones(100, 1)], 1) @ linear - y[500:]) ** 2).mean().item()
print(f"Test MSE: before {before:.3f}, after {after:.3f}, linear regression {base:.3f}")
assert after < base / 2, "the network should easily beat linear regression here"
print("All checks passed")
