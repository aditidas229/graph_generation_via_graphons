import numpy as np
from src.mapping import map_graphon

def sample_graph(n_nodes, A_base, bins, rho = 1.0):
    """Generates new adjacency matrix based on a given matrix A."""
    rng = np.random.default_rng()

    # 1a. Draw uniform latent coordinates U_1, ..., U_n ; sort for pattern visibility when plotting
    U = np.sort(rng.uniform(low = 0.0, high = 1.0, size = n_nodes))

    # 1b. Initialize new discrete adjacency matrix with zeros
    A_new = np.zeros((n_nodes, n_nodes), dtype = int)

    # 2. Loop over upper triangle (i < j)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            # 2a. Lookup bin W(U_i, U_j) from graphon
            base_prob = map_graphon(U[i], U[j], A_base, bins)

            # 2b. (Optional) Apply sparsity multiplier
            edge_prob = min(1.0, rho * base_prob)

            # 2c. Bernoulli flip to apply edge or not (1/0)
            if rng.random() < edge_prob:
                A_new[i, j], A_new[j, i] = 1, 1 # Mirroring for undirected graphs

    return A_new, U