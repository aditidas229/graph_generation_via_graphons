import torch.optim as optim
from src.loss import structural_loss

def train_graphon_model(model, penalties, target_densities = None, epochs=300, lr=0.01):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    print(f"\nStarting optimization for {model.__class__.__name__}...")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        W = model()
        loss = structural_loss(W, penalties, target_densities)
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d} | Penalty (Loss): {loss.item():.6f}")
            
    return model