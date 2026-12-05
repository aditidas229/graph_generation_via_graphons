import os
import time
import json
import random
import torch
import torch.nn.functional as F

from src.data_loader import load_synthetic_data
from src.generators import LowRankGraphonGenerator, MLPGraphonGenerator
from src.homomorphism import calculate_density
from src.training import train_graphon_model
from src.projector import hybrid_projector
from src.eval import evaluate_single_run, aggregate_runs
from src.outputs import format_summary_table

# 1. Dataset Configurations
DATASET_CONFIGS = {
    "planar": {
        "train_path": "data/synthetic/planar/train.pt",
        "test_path": "data/synthetic/planar/test.pt",
        "penalties": {"K2": 1.0, "K3": 5.0, "C4": 10.0},
        "target_zero_motifs": [],
    },
    "tree": {
        "train_path": "data/synthetic/tree/train.pt",
        "test_path": "data/synthetic/tree/test.pt",
        "penalties": {"K2": 1.0, "K3": 10.0},
        "target_zero_motifs": ["K3"],
    },
    "lobster": {
        "train_path": "data/synthetic/lobster/train.pt",
        "test_path": "data/synthetic/lobster/test.pt",
        "penalties": {"K2": 1.0, "K3": 10.0},
        "target_zero_motifs": ["K3"],
    },
}

# 2. Helper Functions
def compute_empirical_targets(train_adjs, penalties, zero_motifs):
    """Computes average target subgraph densities across the training split."""
    targets = {}
    for shape in penalties.keys():
        if shape in zero_motifs:
            targets[shape] = 0.0
        else:
            densities = [calculate_density(adj, shape).item() for adj in train_adjs]
            targets[shape] = sum(densities) / len(densities)
    return targets

def resize_graphon(W, target_n):
    """Resizes an [N_max, N_max] continuous graphon to [target_n, target_n]."""
    if W.shape[0] == target_n:
        return W
    W_4d = W.unsqueeze(0).unsqueeze(0)
    W_resized = F.interpolate(W_4d, size=(target_n, target_n), mode="bilinear", align_corners=False)
    W_out = W_resized.squeeze(0).squeeze(0)
    W_out = 0.5 * (W_out + W_out.T)
    W_out.fill_diagonal_(0.0)
    return W_out

def sample_raw_bernoulli(W_prob):
    """Unprojected symmetric Bernoulli sampling for no-projector ablation."""
    upper = torch.triu(torch.bernoulli(W_prob), diagonal=1)
    return upper + upper.T

def generate_batch(W_master, node_counts, dataset_type, use_projector, batch_size=100):
    """Generates a batch of discrete graphs matching the empirical node count distribution."""
    batch = []
    sampled_sizes = random.choices(node_counts, k=batch_size)
    with torch.no_grad():
        for n in sampled_sizes:
            W_sub = resize_graphon(W_master, n)
            if use_projector:
                adj = hybrid_projector(W_sub, constraint_type=dataset_type)
            else:
                adj = sample_raw_bernoulli(W_sub)
            batch.append(adj)
    return batch

# 3. Main Experiment
def run_synthetic_benchmark(epochs=300, num_runs=5, batchsize=100):
    os.makedirs("results", exist_ok=True)
    all_results = {}

    for dataset_name, cfg in DATASET_CONFIGS.items():
        print(f"\n>>> Loading {dataset_name} splits...")
        train_adjs = load_synthetic_data(cfg["train_path"])
        test_adjs = load_synthetic_data(cfg["test_path"])

        node_counts = [adj.shape[0] for adj in train_adjs]
        max_n = max(node_counts)
        target_densities = compute_empirical_targets(
            train_adjs, cfg["penalties"], cfg["target_zero_motifs"]
        )
        print(f"Loaded {len(train_adjs)} train / {len(test_adjs)} test graphs (N up to {max_n}).")
        print(f"Empirical targets: {target_densities}")

        # 1. Train both continuous graphon generators
        lr_model = LowRankGraphonGenerator(num_nodes=max_n, embedding_dim=16)
        mlp_model = MLPGraphonGenerator(num_nodes=max_n, embedding_dim=64, hidden_dim=64)

        lr_model = train_graphon_model(lr_model, cfg["penalties"], target_densities, epochs=epochs, lr=0.02)
        mlp_model = train_graphon_model(mlp_model, cfg["penalties"], target_densities, epochs=epochs, lr=0.0001)

        with torch.no_grad():
            W_lr = lr_model()
            W_mlp = mlp_model()

        # 2. Evaluate variants across 5 independent sampling runs
        variants = [
            ("LowRank + Raw", W_lr, False),
            ("LowRank + Proj", W_lr, True),
            ("MLP + Raw", W_mlp, False),
            ("MLP + Proj", W_mlp, True),
        ]

        dataset_summary = {}
        for variant_name, W_master, use_proj in variants:
            print(f"Evaluating {variant_name} across {num_runs} runs...")
            run_metrics = []
            for run_idx in range(num_runs):
                torch.manual_seed(100 + run_idx)
                random.seed(100 + run_idx)

                t0 = time.time()
                gen_batch = generate_batch(W_master, node_counts, dataset_name, use_projector=use_proj, batch_size=batchsize)
                t1 = time.time()
                metrics = evaluate_single_run(gen_batch, train_adjs, test_adjs, dataset_type=dataset_name)
                t2 = time.time()

                print(f"  Run {run_idx + 1}/{num_runs} | gen: {t1 - t0:.1f}s | eval: {t2 - t1:.1f}s", flush=True)
                run_metrics.append(metrics)

            dataset_summary[variant_name] = aggregate_runs(run_metrics)

        table_str = format_summary_table(dataset_name, dataset_summary, runs=num_runs, batch_size=batchsize)
        print(table_str)
        all_results[dataset_name] = dataset_summary

    with open("results/synthetic_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved full results to results/synthetic_results.json")


if __name__ == "__main__":
    run_synthetic_benchmark()