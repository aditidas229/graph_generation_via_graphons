import torch
import os
from src.generators import MLPGraphonGenerator, LowRankGraphonGenerator
from src.training import train_graphon_model
from src.homomorphism import calculate_density
from src.data_loader import clean_retailrocket
import matplotlib.pyplot as plt
import networkx as nx
from src.projector import hybrid_projector

if __name__ == "__main__":
    benchmark_path = "outputs/ecommerce_benchmark.pt"
    
    # 1. Load the data (and build it from the CSV if it doesn't exist yet)
    if not os.path.exists(benchmark_path):
        print("Dataset not found. Building from RetailRocket CSV...")
        # Make sure events.csv is in your root folder!
        target_W = clean_retailrocket(csv_path="data/events.csv", subset_size=50)
    else:
        target_W = torch.load(benchmark_path)
        
    true_num_nodes = target_W.shape[0]
    print(f"\nLoaded e-commerce benchmark with {true_num_nodes} nodes.")
    
    # 2. Define the bipartite rules (Heavily penalize triangles and single edges for sparsity)
    experiment_penalties = {"K3": 1.0, "K2": 0.1}
    
    # 3. Pre-compute the ground-truth measurements from the dataset
    target_densities = {}
    for shape in experiment_penalties.keys():
        target_densities[shape] = calculate_density(target_W, shape).item()
        print(f"Target {shape} density to match: {target_densities[shape]:.6f}")
    
    # 4. Train the baselines against the real e-commerce data
    model_a = LowRankGraphonGenerator(true_num_nodes, embedding_dim=4)
    train_graphon_model(model_a, experiment_penalties, target_densities, epochs=300)
    
    model_b = MLPGraphonGenerator(true_num_nodes, embedding_dim=4, hidden_dim=16)
    train_graphon_model(model_b, experiment_penalties, target_densities, epochs=300)

    # 1. Detach the trained MLP blueprint
    W_final = model_b().detach()
    W_sym = (W_final + W_final.T) / 2.0 # Enforces symmetry ; e.g., for W[i, j] = 0.4501 and W[j, i] = 0.4499 - averages the two

    # 2. Pure MLP Output (Blind coin flips)
    raw_adjacency = torch.bernoulli(W_sym).numpy()
    G_raw = nx.from_numpy_array(raw_adjacency)

    # 3. Strictly Projected Output (Safeguard applied)
    # We had 50 users and 50 items in our subset
    projected_adjacency = hybrid_projector(W_sym, num_users=50).numpy()
    G_projected = nx.from_numpy_array(projected_adjacency)

    # 4. Visualize the comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    nx.draw(G_raw, ax=axes[0], node_size=30, node_color="red", alpha=0.6, edge_color="gray")
    axes[0].set_title("Pure MLP (May contain accidental cycles/cliques)")

    nx.draw(G_projected, ax=axes[1], node_size=30, node_color="green", alpha=0.6, edge_color="gray")
    axes[1].set_title("Hybrid Projector (Strictly Bipartite & Acyclic)")

    plt.savefig("outputs/projector_comparison.png")
    print("Saved projector comparison to outputs/projector_comparison.png")