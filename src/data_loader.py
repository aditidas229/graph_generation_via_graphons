import torch
import networkx as nx


def load_synthetic_data(file_path):
    """Loads .pt file and standardizes into list of N x N float32 adjacency tensors."""
    data = torch.load(file_path, weights_only=False)
    sample = data[0] if isinstance(data, (list, tuple)) else data

    adjacencies = []

    if isinstance(sample, nx.Graph):
        for G in data:
            adj = torch.tensor(nx.to_numpy_array(G), dtype=torch.float32)
            adjacencies.append(adj)
    elif isinstance(sample, torch.Tensor):
        if isinstance(data, torch.Tensor) and data.dim() == 3:
            adjacencies = [data[i].float() for i in range(data.shape[0])]
        else:
            adjacencies = [adj.float() for adj in data]

    return adjacencies