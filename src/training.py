import torch.optim as optim
from src.loss import loss_fn

def train_graphon_model(model, penalties, target_densities, epochs=300, lr=0.01):
    """Trains model according to the given penalties and target densities."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    print(f"\nStarting optimization for {model.__class__.__name__}...")

    for epoch in range(epochs):
        optimizer.zero_grad()
        W = model()
        loss = loss_fn(W, penalties, target_densities)
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d} | Penalty (Loss): {loss.item():.6f}")

    return model