import torch
from src.homomorphism import calculate_density

def structural_loss(W, penalties, target_densities = None):
    """
    Computes the structural constraint loss: L(W) = sum(lambda_r * t(H_r, W)^2)
    
    Inputs:
        W: The N x N continuous graphon matrix (from any generator).
        penalties: A dictionary of shapes and their weights (e.g., {"K3": 1.0}).

    Outputs:
        total_loss: The corresponding loss.
    """
    total_loss = 0.0
    
    for subgraph_name, lambda_weight in penalties.items():
        # 1. Measure the density of the shape in the blueprint W
        density = calculate_density(W, subgraph_name)

        # 1a. If there is a "ground truth", we should match it; otherwise, drive the loss to 0.
        if target_densities and subgraph_name in target_densities:
            target = target_densities[subgraph_name]
        else:
            target = 0.0 
        
        # 2. Square it and multiply by the importance weight
        shape_loss = lambda_weight * ((density - target) ** 2)
        
        # 3. Add it to the total penalty
        total_loss += shape_loss
        
    return total_loss