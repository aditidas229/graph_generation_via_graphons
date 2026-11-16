import numpy as np
import torch
import networkx as nx
from scipy.linalg import eigh
import pygsp
from src.projector import is_valid_lobster
import warnings

warnings.filterwarnings("ignore", message="The hashes produced for graphs")

# 1. Graph Metric Calculations

def _to_nx(adj):
    """
    Converts a 2D PyTorch tensor or NumPy array into a clean undirected NetworkX graph.
    
    Inputs:
    - adj: Tensor/array. 

    Outputs:
    - Corresponding NetworkX graph.
    """
    if isinstance(adj, torch.Tensor):
        adj = adj.detach().cpu().numpy()
    adj_bin = (adj > 0.5).astype(int)
    np.fill_diagonal(adj_bin, 0)
    return nx.from_numpy_array(adj_bin)


def get_degree_hist(graphs, max_deg=100):
    """
    Calculates node degree distributions.

    Inputs:
    - graphs: Graphs for which to calculate metrics.
    - max_deg = Maximum number of degrees for a node.

    Outputs:
    - Node degree distributions.
    """
    hists = []
    for G in graphs:
        degs = [d for _, d in G.degree()]
        hist, _ = np.histogram(degs, bins=max_deg, range=(0, max_deg), density=False)
        hists.append(hist / max(len(degs), 1))
    return np.array(hists)


def get_clustering_hist(graphs, bins=50):
    """
    Calculates clustering coefficient distributions.

    Inputs:
    - graphs: Graphs for which to calculate metrics.
    - bins = Bins in distribution.

    Outputs:
    - Clustering coefficient distributions.
    """
    hists = []
    for G in graphs:
        coeffs = list(nx.clustering(G).values())
        hist, _ = np.histogram(coeffs, bins=bins, range=(0.0, 1.0), density=False)
        hists.append(hist / max(len(coeffs), 1))
    return np.array(hists)


def get_spectral_hist(graphs, bins=50):
    """
    Calculates distribution of normalized Laplacian eigenvalues in [0, 2].
    
    Inputs:
    - graphs: Graphs for which to calculate metrics.
    - bins = Bins in distribution.
    
    Outputs:
    - Spectral distributions.

    """
    hists = []
    for G in graphs:
        if G.number_of_nodes() == 0:
            hists.append(np.zeros(bins))
            continue
        L = nx.normalized_laplacian_matrix(G).toarray()
        evals = eigh(L, eigvals_only=True)
        hist, _ = np.histogram(evals, bins=bins, range=(0.0, 2.0), density=False)
        hists.append(hist / max(len(evals), 1))
    return np.array(hists)

def get_wavelet_hist(graphs, bins=50, scales=4):
    """
    Calculates distribution of graph wavelet transform coefficients.
    
    Inputs:
    - graphs: Graphs for which to calculate metrics.
    - bins: Bins in distribution.
    - scales: Number of filters to decompose graph structure.

    Outputs:
    - Wavelet distribution.
    """
    hists = []
    for G in graphs:
        N = G.number_of_nodes()
        if N < 2 or G.number_of_edges() == 0:
            hists.append(np.zeros(bins))
            continue
        A = nx.to_numpy_array(G)
        with np.errstate(divide="ignore", invalid="ignore"):
            gsp_G = pygsp.graphs.Graph(A)
            gsp_G.estimate_lmax()
            filter_bank = pygsp.filters.MexicanHat(gsp_G, Nf=scales)
            coeffs = filter_bank.filter(np.eye(N)).flatten()

        coeffs = np.nan_to_num(coeffs, nan=0.0, posinf=0.0, neginf=0.0)
        hist, _ = np.histogram(coeffs, bins=bins, range=(-1.0, 1.0), density=False)
        hists.append(hist / max(len(coeffs), 1))
    return np.array(hists)

def get_orbit_counts(graphs, max_samples=2000):
    """
    Counts normalized frequencies of the 6 connected 4-node induced subgraphs:
    [P4 (path), S3 (claw), C4 (cycle), tailed-triangle, diamond, K4].
    For computational efficiency, uses Monte Carlo sampling.

    Inputs:
    - graphs: Graphs for which to calculate metrics.
    - max_samples: Sampling cap.

    Outputs:
    - Calculated orbit counts.
    """
    rng = np.random.default_rng(42)
    vecs = []
    for G in graphs:
        counts = np.zeros(6, dtype=np.float64)
        n = G.number_of_nodes()
        if n < 4 or G.number_of_edges() < 3:
            vecs.append(counts)
            continue

        A = nx.to_numpy_array(G, dtype=int)
        idx = np.array([rng.choice(n, size=4, replace=False) for _ in range(max_samples)])
        sub_A = A[idx[:, :, None], idx[:, None, :]]
        degs = np.sort(sub_A.sum(axis=-1), axis=-1)  # [max_samples, 4]
        edges = degs.sum(axis=-1) // 2

        valid = (degs[:, 0] >= 1) & (edges >= 3)
        degs = degs[valid]
        edges = edges[valid]

        counts[0] = np.sum((edges == 3) & (degs[:, 1] == 1) & (degs[:, 2] == 2))  # P4 [1,1,2,2]
        counts[1] = np.sum((edges == 3) & (degs[:, 2] == 1))                      # S3 [1,1,1,3]
        counts[2] = np.sum((edges == 4) & (degs[:, 0] == 2))                      # C4 [2,2,2,2]
        counts[3] = np.sum((edges == 4) & (degs[:, 0] == 1))                      # Tailed-tri [1,2,2,3]
        counts[4] = np.sum(edges == 5)                                            # Diamond
        counts[5] = np.sum(edges == 6)                                            # K4

        total = counts.sum()
        vecs.append(counts / total if total > 0 else counts)
    return np.array(vecs)

# 2. Maximum Mean Discrepancy (MMD) Calculation

def compute_mmd(X, Y, sigma=1.0):
    """
    Calculates unbiased squared MMD.
    
    Inputs:
    - X: 2D NumPy array of feature vectors.
    - Y: 2D NumPy array of feature vectors.
    - sigma: Scale for Gaussian RBF kernel calculation.

    Outputs:
    - 
    """
    if len(X) < 2 or len(Y) < 2:
        return 0.0
    XX = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    YY = np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    XY = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)

    gamma = 1.0 / (2.0 * (sigma ** 2))
    K_XX = np.exp(-gamma * XX)
    K_YY = np.exp(-gamma * YY)
    K_XY = np.exp(-gamma * XY)

    n = len(X)
    m = len(Y)
    mmd_sq = (
        (np.sum(K_XX) - np.trace(K_XX)) / (n * (n - 1))
        + (np.sum(K_YY) - np.trace(K_YY)) / (m * (m - 1))
        - 2.0 * np.mean(K_XY)
    )
    return float(max(mmd_sq, 0.0))


# 3. Structural Validity, Property & V.U.N. Calculation

def check_graph_constraints(G, dataset_type, num_users=None):
    """
    Checks for structurally valid graphs.

    Inputs:
    - G: Graph.
    - dataset_type: ['tree', 'lobster', 'planar', 'bipartite'].
    - num_users: Used for bipartite graphs.

    Outputs:
    - prop: strict adherence to the projector's negative constraint.
    - valid: holistic dataset validity (requires connectedness for synthetic graphs).
    """
    is_conn = nx.is_connected(G) if G.number_of_nodes() > 0 else False

    if dataset_type == "tree":
        prop = nx.is_forest(G)
        valid = prop and is_conn
    elif dataset_type == "lobster":
        prop = is_valid_lobster(G)
        valid = prop and is_conn
    elif dataset_type == "planar":
        prop, _ = nx.check_planarity(G)
        valid = prop and is_conn
    elif dataset_type == "bipartite":
        if num_users is not None:
            prop = all((u < num_users) != (v < num_users) for u, v in G.edges()) # no edge connects two nodes to the same partition
        else:
            prop = nx.is_bipartite(G)

        valid = prop and (G.number_of_edges() > 0) # valid = bipartite + non-empty
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    return prop, valid


def _are_isomorphic(G1, G2):
    """
    Checks whether two graphs are structurally identical.

    Inputs:
    - G1, G2: Graph 1, Graph 2.

    Outputs:
    - Boolean (T/F) indicating whether the graphs are isomorphic.
    """
    if not nx.could_be_isomorphic(G1, G2):
        return False
    return nx.is_isomorphic(G1, G2)

def graph_hash(G):
    """
    Weisfeiler-Lehman structural hash to check isomorphism.
    
    Inputs:
    - G: Graph.

    Outputs:
    - WL Graph hash.
    """
    return nx.weisfeiler_lehman_graph_hash(G)

# 4. Main Single-Run & Multi-Run Evaluators

def evaluate_single_run(gen_adjs, train_adjs, test_adjs, dataset_type, num_users=None):
    """
    Computes all metrics for a single batch of generated graphs (e.g. 100 graphs).
    
    Inputs:
    - gen_adjs: Generated dataset.
    - train_adjs: Train dataset.
    - test_adjs: Test dataset.
    - dataset_type: ['tree', 'lobster', 'planar', 'bipartite'].
    - num_users: Used for bipartite graphs.

    Outputs:
    - Returns set of metrics for evaluation.

    """
    gen_G = [_to_nx(a) for a in gen_adjs]
    train_G = [_to_nx(a) for a in train_adjs]
    test_G = [_to_nx(a) for a in test_adjs]

    # 1. Metrics
    extractors = {
        "Deg": (get_degree_hist, 1.0),
        "Clus": (get_clustering_hist, 0.1),
        "Orbit": (get_orbit_counts, 0.5),
        "Spec": (get_spectral_hist, 1.0),
        "Wavelet": (get_wavelet_hist, 1.0),
    }

    mmd_scores = {}
    ratios = []

    for name, (fn, sigma) in extractors.items():
        feat_gen = fn(gen_G)
        feat_train = fn(train_G)
        feat_test = fn(test_G)

        gen_mmd = compute_mmd(feat_gen, feat_test, sigma=sigma)
        train_mmd = compute_mmd(feat_train, feat_test, sigma=sigma)

        mmd_scores[name] = gen_mmd
        if train_mmd > 1e-4: # From Madiera et al. - exclude from Average Ratio when train-set MMD = 0
            ratios.append(gen_mmd / train_mmd)

    avg_ratio = float(np.mean(ratios)) if ratios else 0.0

    # 2. Property, Valid, Unique, Novel, V.U.N.
    num_gen = len(gen_G)
    prop_flags = []
    valid_flags = []
    unique_flags = []
    novel_flags = []

    seen_unique = []
    for G in gen_G:
        prop, valid = check_graph_constraints(G, dataset_type, num_users=num_users)
        prop_flags.append(prop)
        valid_flags.append(valid)

        # Unique: non-isomorphic to previously accepted graphs in this batch
        # Novel: non-isomorphic to every graph in the training set
        
        seen_hashes = set()
        train_hashes = {graph_hash(tr) for tr in train_G}

        for G in gen_G:
            prop, valid = check_graph_constraints(G, dataset_type, num_users=num_users)
            prop_flags.append(prop)
            valid_flags.append(valid)

            h = graph_hash(G)
            is_uniq = h not in seen_hashes
            unique_flags.append(is_uniq)
            seen_hashes.add(h)

            is_nov = h not in train_hashes
            novel_flags.append(is_nov)

    vun_flags = [v and u and n for v, u, n in zip(valid_flags, unique_flags, novel_flags)]

    return {
        "Deg": mmd_scores["Deg"],
        "Clus": mmd_scores["Clus"],
        "Orbit": mmd_scores["Orbit"],
        "Spec": mmd_scores["Spec"],
        "Wavelet": mmd_scores["Wavelet"],
        "Ratio": avg_ratio,
        "Valid": 100.0 * np.mean(valid_flags),
        "Unique": 100.0 * np.mean(unique_flags),
        "Novel": 100.0 * np.mean(novel_flags),
        "VUN": 100.0 * np.mean(vun_flags),
        "Property": 100.0 * np.mean(prop_flags),
    }


def aggregate_runs(run_results):
    """
    Aggregates a list of 5 single-run metric dicts into mean ± standard error.
    
    Inputs:
    - run_results: Metrics from prior runs.

    Outputs:
    - summary: Aggregated metrics.
    """
    keys = run_results[0].keys()
    summary = {}
    n_runs = len(run_results)
    for k in keys:
        vals = np.array([r[k] for r in run_results])
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n_runs)) if n_runs > 1 else 0.0
        summary[k] = (mean, se)
    return summary