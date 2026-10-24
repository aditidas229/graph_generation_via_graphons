import argparse
import yaml
import numpy as np
from src.mapping import get_bins, map_graphon
from src.sampling import sample_graph
from src.visualization import plot_graphon_comparison

def main():
    parser = argparse.ArgumentParser(description="Run Graphon Sampling Comparison")
    parser.add_argument("--config", type=str, default="configs/baseline_checkerboard.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    n_base = 50
    n_nodes = config["sampling"]["n_nodes"]

    # 1. Define smooth graphon W(x, y) = x * y
    grid = np.linspace(0, 1, n_base)
    A_smooth_base = np.outer(grid, grid)
    bins_smooth = get_bins(n_base)

    # 2. Sample unsorted graph
    rng = np.random.default_rng(42)
    U_unsorted = rng.uniform(0.0, 1.0, size=n_nodes)
    A_unsorted = np.zeros((n_nodes, n_nodes), dtype=int)
    
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            p = map_graphon(U_unsorted[i], U_unsorted[j], A_smooth_base, bins_smooth)
            if rng.random() < p:
                A_unsorted[i, j] = A_unsorted[j, i] = 1

    # 3. Sort by U and generate sparse sample via sample_graph()
    sort_idx = np.argsort(U_unsorted)
    A_sorted = A_unsorted[np.ix_(sort_idx, sort_idx)]
    A_sparse, _ = sample_graph(n_nodes, A_smooth_base, bins_smooth, rho=0.15)

    # 4. Save visualization output
    plot_graphon_comparison(A_smooth_base, A_unsorted, A_sorted, A_sparse)

if __name__ == "__main__":
    main()