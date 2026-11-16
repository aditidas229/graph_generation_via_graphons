import torch

TARGET_SUBGRAPHS = {
    "K3": [(0, 1), (1, 2), (2, 0)],                 # Triangle (forbidden in trees + bipartite)
    "P3": [(0, 1), (1, 2)],                         # 3-Path
    "C4": [(0, 1), (1, 2), (2, 3), (3, 0)],         # 4-Cycle (forbidden in trees)
    "K2": [(0,1)],                                  # Single Edge (sparsity/density)
    "C5": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], # 5-Cycle (forbidden in trees + bipartite)
    "S3": [(0, 1), (0, 2), (0, 3)]                  # 3-Star / Claw (hub constraint)
}

def generate_einsum_args(edge_list):
    """Converts an edge list into an einsum string and counts unique nodes."""
    letters = "ijklmnopqrstuvwxyz"
    
    edge_strings = []
    unique_nodes = set()
    
    for u, v in edge_list: # e.g., for [(0, 1), (1, 2)]: u = 0, v = 1 | u = 1, v = 2
        edge_strings.append(f"{letters[u]}{letters[v]}") # e.g., edge_strings = ["ij", "jk"]
        unique_nodes.update([u, v]) # e.g., unique_nodes = {0, 1, 2}
        
    einsum_str = ",".join(edge_strings) + "->" # e.g., ["ij", "jk"] becomes "ij, jk ->"
    k = len(unique_nodes) # e.g., k = 3
    
    return einsum_str, k

def calculate_density(W, subgraph_name):
    """
    Calculates homomorphism density for a defined subgraph per Lovasz et al:
            t(H, W) = integral_{[0,1]^k} x product_{(i, j) in E(H)} [W(x_i, x_j)] dx_1 x ..., x dx_k
    
    .einsum performs the chained probability calculation (product_{(i, j) in E(H)} [W(x_i, x_j)]) and 
    summation (via ->). Division (/ (N ** k)) discretizes the integration over the [0,1]^k unit hypercube.
    """
    edge_list = TARGET_SUBGRAPHS[subgraph_name]
    einsum_str, k = generate_einsum_args(edge_list)
    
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