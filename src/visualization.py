import numpy as np
import matplotlib.pyplot as plt

def plot_graphon_comparison(A_base, A_unsorted, A_sorted, A_sparse, save_path="outputs/graphon_comparison.png"):
    """Plot the blueprint, unsorted, sorted, and sparse graphs side-by-side."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))

    axes[0].imshow(A_base, cmap='Blues', vmin=0, vmax=1)
    axes[0].set_title("1. Blueprint W(x,y) = x * y")

    axes[1].imshow(A_unsorted, cmap='Greys')
    axes[1].set_title("2. Sampled Graph (Unsorted U)")

    axes[2].imshow(A_sorted, cmap='Greys')
    axes[2].set_title("3. Same Graph (Sorted U, rho=1.0)")

    axes[3].imshow(A_sparse, cmap='Greys')
    axes[3].set_title("4. Sparse Sample (Sorted U, rho=0.15)")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Comparison plot successfully saved to {save_path}")