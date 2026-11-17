# Adapted from ConStruct repository: https://github.com/manuelmlmadeira/ConStruct/tree/main

import warnings
import numpy as np
import torch
import networkx as nx
import pygsp as pg
from scipy.linalg import eigvalsh
from src.projector import has_no_cycles, has_lobster_components

warnings.filterwarnings("ignore", message="The hashes produced for graphs")

# ==========================================
# 1. ConStruct Kernel & MMD Calculation
# ==========================================

def gaussian_tv(x, y, sigma=1.0):
    """Total-variation Gaussian kernel used by Madeira et al.."""
    support_size = max(len(x), len(y))
    x = np.pad(x.astype(float), (0, support_size - len(x)))
    y = np.pad(y.astype(float), (0, support_size - len(y)))
    dist = np.abs(x - y).sum() / 2.0
    return np.exp(-(dist * dist) / (2.0 * sigma * sigma))


def compute_mmd(samples1, samples2, is_hist=True, sigma=1.0):
    """Biased squared MMD matching ConStruct's approach."""
    if is_hist:
        samples1 = [s / (np.sum(s) + 1e-6) for s in samples1]
        samples2 = [s / (np.sum(s) + 1e-6) for s in samples2]

    def _mean_kernel(A, B):
        if len(A) == 0 or len(B) == 0:
            return 1e6
        return sum(gaussian_tv(a, b, sigma=sigma) for a in A for b in B) / (len(A) * len(B))

    return float(
        _mean_kernel(samples1, samples1)
        + _mean_kernel(samples2, samples2)
        - 2.0 * _mean_kernel(samples1, samples2)
    )


# ==========================================
# 2. Feature Extractors
# ==========================================

def _to_nx(adj):
    if isinstance(adj, torch.Tensor):
        adj = adj.detach().cpu().numpy()
    adj_bin = (adj > 0.5).astype(int)
    np.fill_diagonal(adj_bin, 0)
    return nx.from_numpy_array(adj_bin)


def _degree_hists(graphs):
    return [np.array(nx.degree_histogram(G)) for G in graphs if G.number_of_nodes() > 0]


def _clustering_hists(graphs, bins=100):
    return [
        np.histogram(list(nx.clustering(G).values()), bins=bins, range=(0.0, 1.0))[0]
        for G in graphs if G.number_of_nodes() > 0
    ]


def _spectral_hists(graphs):
    hists = []
    for G in graphs:
        if G.number_of_nodes() == 0:
            continue
        try:
            eigs = eigvalsh(nx.normalized_laplacian_matrix(G).todense())
        except Exception:
            eigs = np.zeros(G.number_of_nodes())
        pmf, _ = np.histogram(eigs, bins=200, range=(-1e-5, 2.0))
        hists.append(pmf / max(pmf.sum(), 1))
    return hists


def _wavelet_hists(graphs):
    class _DMG:
        lmax = 2

    filters = pg.filters.Abspline(_DMG, 12)
    bound = np.max(filters.evaluate(np.arange(0, 2, 0.01)))
    hists = []
    for G in graphs:
        if G.number_of_nodes() == 0:
            continue
        L = nx.normalized_laplacian_matrix(G).todense()
        try:
            eigvals, eigvecs = np.linalg.eigh(L)
            ges = filters.evaluate(eigvals)
            linop = np.array([eigvecs @ np.diag(ge) @ eigvecs.T for ge in ges])
            norm_filt = np.sum(linop ** 2, axis=2)
            hist = np.array([np.histogram(x, range=[0, bound], bins=100)[0] for x in norm_filt])
            hists.append(hist.flatten())
        except Exception:
            pass
    return hists


def _orbit_vectors(graphs, max_samples=2000):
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
        degs = np.sort(sub_A.sum(axis=-1), axis=-1)
        edges = degs.sum(axis=-1) // 2

        valid = (degs[:, 0] >= 1) & (edges >= 3)
        degs, edges = degs[valid], edges[valid]

        counts[0] = np.sum((edges == 3) & (degs[:, 1] == 1) & (degs[:, 2] == 2))
        counts[1] = np.sum((edges == 3) & (degs[:, 2] == 1))
        counts[2] = np.sum((edges == 4) & (degs[:, 0] == 2))
        counts[3] = np.sum((edges == 4) & (degs[:, 0] == 1))
        counts[4] = np.sum(edges == 5)
        counts[5] = np.sum(edges == 6)

        total = counts.sum()
        vecs.append(counts / total if total > 0 else counts)
    return vecs


# ==========================================
# 3. Structural Validity, Property & V.U.N.
# ==========================================

def _check_property_and_valid(G, dataset_type, num_users=None):
    is_conn = nx.is_connected(G) if G.number_of_nodes() > 0 else False
    if dataset_type == "tree":
        prop = has_no_cycles(G)
        return prop, (prop and is_conn)
    elif dataset_type == "lobster":
        prop = has_lobster_components(G)
        return prop, (prop and is_conn)
    elif dataset_type == "planar":
        prop, _ = nx.check_planarity(G)
        return prop, (prop and is_conn)
    elif dataset_type == "bipartite":
        if num_users is not None:
            prop = all((u < num_users) != (v < num_users) for u, v in G.edges())
        else:
            prop = nx.is_bipartite(G)
        return prop, (prop and G.number_of_edges() > 0)
    raise ValueError(f"Unknown dataset_type: {dataset_type}")


def _eval_unbiased_fractions(gen_G, train_G, valid_flags):
    """ConStruct uniqueness, novelty, and V.U.N. evaluation via pairwise isomorphism."""
    unique_graphs = []
    count_non_unique = 0
    count_isomorphic_train = 0
    count_vun = 0

    for G, is_valid in zip(gen_G, valid_flags):
        if not is_valid:
            count_non_unique += 1
            continue

        is_unique = True
        for prev in unique_graphs:
            if nx.faster_could_be_isomorphic(G, prev) and nx.is_isomorphic(G, prev):
                count_non_unique += 1
                is_unique = False
                break
            
        if is_unique:
            unique_graphs.append(G)
            is_novel = True
            for tr in train_G:
                if nx.faster_could_be_isomorphic(G, tr) and nx.is_isomorphic(G, tr):
                    count_isomorphic_train += 1
                    is_novel = False
                    break
            if is_novel and is_valid:
                count_vun += 1

    n = float(len(gen_G))
    frac_unique = (n - count_non_unique) / n
    frac_novel = 1.0 - (count_isomorphic_train / n)
    frac_vun = count_vun / n
    return frac_unique, frac_novel, frac_vun


# ==========================================
# 4. Single-Run & Multi-Run Entry Points
# ==========================================

def evaluate_single_run(gen_adjs, train_adjs, test_adjs, dataset_type, num_users=None):
    gen_G = [_to_nx(a) for a in gen_adjs]
    train_G = [_to_nx(a) for a in train_adjs]
    test_G = [_to_nx(a) for a in test_adjs]

    specs = {
        "Deg": (_degree_hists, True, 1.0),
        "Clus": (_clustering_hists, True, 0.1),
        "Orbit": (_orbit_vectors, False, 0.5),
        "Spec": (_spectral_hists, True, 1.0),
        "Wavelet": (_wavelet_hists, True, 1.0),
    }

    mmd_gen, ratios = {}, []
    for name, (fn, is_hist, sigma) in specs.items():
        f_gen, f_train, f_test = fn(gen_G), fn(train_G), fn(test_G)
        g_mmd = compute_mmd(f_test, f_gen, is_hist=is_hist, sigma=sigma)
        t_mmd = compute_mmd(f_test, f_train, is_hist=is_hist, sigma=sigma)
        mmd_gen[name] = g_mmd
        if t_mmd > 1e-8:
            ratios.append(g_mmd / t_mmd)

    prop_flags, valid_flags = zip(*[_check_property_and_valid(G, dataset_type, num_users) for G in gen_G])
    frac_unique, frac_novel, frac_vun = _eval_unbiased_fractions(gen_G, train_G, valid_flags)

    return {
        "Deg": mmd_gen["Deg"],
        "Clus": mmd_gen["Clus"],
        "Orbit": mmd_gen["Orbit"],
        "Spec": mmd_gen["Spec"],
        "Wavelet": mmd_gen["Wavelet"],
        "Ratio": float(np.mean(ratios)) if ratios else 0.0,
        "Valid": 100.0 * float(np.mean(valid_flags)),
        "Unique": 100.0 * frac_unique,
        "Novel": 100.0 * frac_novel,
        "VUN": 100.0 * frac_vun,
        "Property": 100.0 * float(np.mean(prop_flags)),
    }


def aggregate_runs(run_results):
    keys = run_results[0].keys()
    summary = {}
    n_runs = len(run_results)
    for k in keys:
        vals = np.array([r[k] for r in run_results])
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n_runs)) if n_runs > 1 else 0.0
        summary[k] = (mean, se)
    return summary