import numpy as np
from src.mapping import map_graphon

def sample_graph(n_nodes, A_base, bins, rho = 1.0):
    """
    [Description]

    Inputs:
    - n_nodes: How many nodes you want in your new generated graph.
    - A_base: Adjacency matrix; input to map_graphon.
    - bins: Indices of evenly partitioned unit square; output of get_bins, input to map_graphon.
    - rho: Sparsity multiplier, in [0, 1]; default = 1.0.

    Outputs:
    - A_new: Newly generated adjacency matrix.
    - U: Sampled uniform coordinates.
    """
    rng = np.random.default_rng()

    # 1a. Draw uniform latent coordinates U_1, ..., U_n ; sort for pattern visibility
    U = np.sort(rng.uniform(low = 0.0, high = 1.0, size = n_nodes))

    # 1b. Initialize discrete adjacency matrix with zeros
    A_new = np.zeros((n_nodes, n_nodes), dtype = int)

    # 2. Loop over upper triangle (i < j)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            # 2a. Lookup W(U_i, U_j) from graphon
            base_prob = map_graphon(U[i], U[j], A_base, bins)

            # 2b. (Optional) Apply sparsity multiplier
            edge_prob = min(1.0, rho * base_prob)

            # 2c. Bernoulli flip to apply edge or not (1/0)
            if rng.random() < edge_prob:
                A_new[i, j], A_new[j, i] = 1, 1 # mirrored for undirected graphs

    return A_new, U