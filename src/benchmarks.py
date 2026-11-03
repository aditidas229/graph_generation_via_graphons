import torch
import networkx as nx

def generate_lobster_benchmark(num_nodes, p1=0.7, p2=0.3, set_seed = None):
    """Generates a random lobster graph and returns its continuous adjacency matrix."""
    # A lobster graph is a tree where every node is within 2 steps of a central path
    G = nx.random_lobster_graph(num_nodes, p1, p2, seed = set_seed)
    
    # Convert to a PyTorch tensor (floats, so it matches our continuous pipeline)
    adjacency = nx.to_numpy_array(G)
    return torch.tensor(adjacency, dtype=torch.float32)

def generate_grid_benchmark(rows, cols):
    """Generates a 2D planar grid and returns its continuous adjacency matrix."""
    G = nx.grid_2d_graph(rows, cols)
    
    adjacency = nx.to_numpy_array(G)
    return torch.tensor(adjacency, dtype=torch.float32)

def generate_acyclic_tree_benchmark(num_nodes):
    """Generates a random acyclic tree and returns its continuous adjacency matrix."""
    G = nx.random_tree(num_nodes)
    
    adjacency = nx.to_numpy_array(G)
    return torch.tensor(adjacency, dtype=torch.float32)