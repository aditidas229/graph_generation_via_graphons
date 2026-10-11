import numpy as np

def get_bins(n):
    """
    Divides a continuous unit square into n equal bins.

    Inputs:
    - Number of vertices in adjacency matrix.

    Outputs:
    - Indices of an evenly partitioned unit square.
    """
    return np.linspace(0.0, 1.0, n + 1)

def map_graphon(x, y, A, bins):
    """
    Finds which bin the coordinates (x, y) fall into and looks
    up the connection status in the adjacency matrix A.

    Inputs:
    - (x, y): Coordinates to look up.
    - A: Adjacency matrix.
    - bins: Indices from evenly partitioned unit square.
    
    Outputs:
    - Node linkage status in A.
    """
    n = A.shape[0]

    bin_x = np.digitize(x, bins) - 1
    bin_y = np.digitize(y, bins) - 1

    bin_x = np.clip(bin_x, 0, n - 1)
    bin_y = np.clip(bin_y, 0, n - 1)

    return A[bin_x, bin_y]

def sample_graph(n_nodes, A_base, bins, rho = 1.0):
    """
    [Description]

    Inputs:
    - n_nodes: How many nodes you want in your new generated graph.
    - A_base: Adjacency matrix; input to map_graphon.
    - bins: Indices of evenly partitioned unit square; output of get_bins, input to map_graphon.
    - rho: Sparsity multiplier, in [0, 1]; default = 1.0.

    Outputs:
    - 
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