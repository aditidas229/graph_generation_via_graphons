import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.optim as optim
import os

def plot_graphon_comparison(A_base, A_unsorted, A_sorted, A_sparse, save_path="outputs/graphon_comparison.png"):
    """Plot the blueprint, unsorted, sorted, and sparse graphs side-by-side. | Phase 1"""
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

def compare_models(model_a, model_b, filename="model_comparison.png"):
    """Samples graphs from both trained models and plots them side-by-side. | Phase 2"""
    
    # 1. Sample Model A (Low-Rank)
    W_a = model_a().detach()
    W_sym_a = (W_a + W_a.T) / 2.0
    G_a = nx.from_numpy_array(torch.bernoulli(W_sym_a).numpy())
    
    # 2. Sample Model B (MLP)
    W_b = model_b().detach()
    W_sym_b = (W_b + W_b.T) / 2.0
    G_b = nx.from_numpy_array(torch.bernoulli(W_sym_b).numpy())
    
    # 3. Set up the side-by-side canvas
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    
    # Plot A
    nx.draw(G_a, ax=axes[0], node_size=50, node_color="blue", alpha=0.6, edge_color="gray")
    axes[0].set_title("Low-Rank Baseline")
    
    # Plot B
    nx.draw(G_b, ax=axes[1], node_size=50, node_color="red", alpha=0.6, edge_color="gray")
    axes[1].set_title("MLP Generator")
    
    # 4. Save to the outputs directory
    os.makedirs("outputs", exist_ok=True)
    filepath = f"outputs/{filename}"
    plt.savefig(filepath)
    plt.close()
    
    print(f"Comparison graph saved to {filepath}")