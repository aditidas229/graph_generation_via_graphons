import torch
from src.homomorphism import calculate_density


def loss_fn(W, penalties, target_densities=None):
    """Computes MSE loss between W's homomorphism densities and target values."""
    total_loss = 0.0

    for subgraph_name, weight in penalties.items():
        density = calculate_density(W, subgraph_name)
        target = target_densities.get(subgraph_name, 0.0) if target_densities else 0.0
        total_loss += weight * ((density - target) ** 2)

    return total_loss