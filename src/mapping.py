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