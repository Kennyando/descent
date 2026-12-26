"""Worked example: a PyTorch CLASSIFIER. Laptop only.
Is a point inside a circle? The exercise predicts a number."""
import torch
from torch import nn

torch.manual_seed(0)
X = torch.rand(400, 2) * 2 - 1                   # points from -1 to 1
y = ((X**2).sum(dim=1) < 0.5).float().unsqueeze(1)
print(y.shape)  # → torch.Size([400, 1])
# unsqueeze(1) turned (400,) into (400, 1), to match the output

# Two hidden layers, tanh activations. No sigmoid at the end,
# because the loss below includes it
model = nn.Sequential(
    nn.Linear(2, 8), nn.Tanh(),
    nn.Linear(8, 8), nn.Tanh(),
    nn.Linear(8, 1),
)
# (2*8 + 8) + (8*8 + 8) + (8*1 + 1)
print(sum(p.numel() for p in model.parameters()))  # → 105

opt = torch.optim.SGD(model.parameters(), lr=0.5)
loss_fn = nn.BCEWithLogitsLoss()

# No loader here: every step uses all the rows
model.train()
for step in range(1500):
    opt.zero_grad()                 # forget the old gradients
    loss = loss_fn(model(X), y)     # predict and measure
    loss.backward()                 # find every gradient
    opt.step()                      # update every weight

# Evaluation: fresh points, no gradients recorded
X_new = torch.rand(200, 2) * 2 - 1
y_new = ((X_new**2).sum(dim=1) < 0.5).unsqueeze(1)
model.eval()
with torch.no_grad():
    guess = model(X_new) > 0        # above 0 means "inside"
accuracy = (guess == y_new).float().mean().item()   # plain number
print(accuracy > 0.9)  # → True
