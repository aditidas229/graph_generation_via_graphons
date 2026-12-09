# Constrained Graph Generation via Continuous Graphons

Continuous graphon baselines (**Low-Rank** and **MLP** generators) trained directly on differentiable homomorphism density losses ($K_2, K_3, C_4$) and paired with the discrete structural projector from [ConStruct (Madeira et al., 2024)](https://arxiv.org/abs/2406.03940). Evaluated on the **Planar**, **Tree**, and **Lobster** synthetic benchmarks using the SPECTRE evaluation suite.

Please refer to [final_report.pdf](final_report.pdf) for the project report, and [notebooks/exploratory.ipynb](notebooks/exploratory.ipynb) for a step-by-step walkthrough of the methodology.

## Repository Structure

```text
├── main.py                        # End-to-end training, generation, and evaluation script
├── src/
│   ├── generators.py              # LowRankGraphonGenerator & MLPGraphonGenerator
│   ├── homomorphism.py            # Differentiable motif density calculations (K2, K3, C4)
│   ├── loss.py                    # Weighted MSE homomorphism loss
│   ├── training.py                # Graphon optimization loop
│   ├── projector.py               # Structural projector (Planar, Tree, Lobster)
│   ├── eval.py                    # SPECTRE MMD metrics and V.U.N. evaluation
│   ├── data_loader.py             # Loads train/test .pt splits
│   └── outputs.py                 # Formats saved JSON results into summary tables
├── results/
│   └── synthetic_results.json     # Pre-computed 5-run × 100-graph benchmark results
├── notebooks/
│   └── exploratory.ipynb          # Exploratory experiments
└── archive/                       # Earlier prototypes and scripts
