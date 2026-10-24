import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
from src.mapping import get_bins, map_graphon
from src.sampling import sample_graph

def main():
    parser = argparse.ArgumentParser(description="Run Graphon Generation Baseline")
    parser.add_argument("--config", type=str, default="configs/baseline_checkerboard.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    n = config["graphon"]["n_base"]
    points = config["graphon"]["grid_points"]
    n_nodes = config["sampling"]["n_nodes"]

    # 1. Setup checkerboard
    A = np.array([[(i + j) % 2 for j in range(n)] for i in range(n)])
    bins = get_bins(n)

    # 2. Continuous grid mapping
    x_vals = np.linspace(0, 1, points)
    y_vals = np.linspace(0, 1, points)
    W_grid = np.zeros((points, points))
    
    for i, x in enumerate(x_vals):
        for j, y in enumerate(y_vals):
            W_grid[i, j] = map_graphon(x, y, A, bins)

    # 3. Plotting & Verification
    plt.imshow(W_grid, cmap='gray', extent=[0, 1, 1, 0])
    plt.title(f"Continuous Graphon W(x, y) - {config['experiment']['name']}")
    plt.colorbar()
    plt.savefig("outputs/output_graphon.png")
    plt.close()
    print(f"Successfully generated baseline graphon. Saved output to output_graphon.png")

if __name__ == "__main__":
    main()