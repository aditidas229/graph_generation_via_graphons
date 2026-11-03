import torch

TARGET_SUBGRAPHS = {
    "K3": [(0, 1), (1, 2), (2, 0)],         # Triangle
    "P3": [(0, 1), (1, 2)],                 # 3-Path
    "C4": [(0, 1), (1, 2), (2, 3), (3, 0)], # 4-Cycle
    "K2": [(0,1)]                           # Single Edge
}

def _generate_einsum_args(edge_list):
    """Converts an edge list into an einsum string and counts unique nodes."""
    letters = "ijklmnopqrstuvwxyz"
    
    edge_strings = []
    unique_nodes = set()
    
    for u, v in edge_list:
        edge_strings.append(f"{letters[u]}{letters[v]}")
        unique_nodes.update([u, v])
        
    einsum_str = ",".join(edge_strings) + "->"
    k = len(unique_nodes)
    
    return einsum_str, k

def calculate_density(W, subgraph_name):
    """Calculates homomorphism density for any defined subgraph."""
    edge_list = TARGET_SUBGRAPHS[subgraph_name]
    einsum_str, k = _generate_einsum_args(edge_list)
    
    N = W.shape[0]
    
    # Create a list of Ws, one for each edge. (e.g., 3 edges = [W, W, W])
    W_list = [W] * len(edge_list) # W is N x N
    
    # *W_list unpacks the list so einsum reads it as: torch.einsum(str, W, W, ...) - chaining probabilities from each node in [0,1]
    density = torch.einsum(einsum_str, *W_list) / (N ** k)
    # e.g.,
    # for P3: density = torch.einsum('ij,jk->', W, W) / (N ** 3)
    # for K3: density = torch.einsum('ij,jk,ki->', W, W, W) / (N ** 3)
    # for C4: density = torch.einsum('ij,jk,kl,li->', W, W, W, W) / (N ** 4)
    
    return density