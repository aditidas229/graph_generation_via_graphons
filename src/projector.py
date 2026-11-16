# Adapted from ConStruct repository: https://github.com/manuelmlmadeira/ConStruct/tree/main

import random
import torch
import networkx as nx


def has_no_cycles(G):
    """Acyclicity check (forest): N nodes must have < N edges and no cycles."""
    if G.number_of_edges() >= G.number_of_nodes():
        return False
    return nx.is_forest(G)


def is_linear_graph(G):
    """Checks if a connected component is a simple path (or isolated node)."""
    n = G.number_of_nodes()
    deg_one = sum(1 for _, d in G.degree() if d == 1)
    deg_two = sum(1 for _, d in G.degree() if d == 2)
    return (deg_one == 2 and deg_two == n - 2) or (deg_one == 0 and deg_two == 0)


def has_lobster_components(G):
    """Madeira et al. exact check: acyclic, and every component reduces to a path after 2 leaf-peels."""
    if not has_no_cycles(G):
        return False
    H = G.copy()
    for _ in range(2):
        leaves = [n for n, d in H.degree() if d == 1]
        H.remove_nodes_from(leaves)
    for comp in nx.connected_components(H):
        if not is_linear_graph(H.subgraph(comp)):
            return False
    return True


def is_valid_edge_addition(G, constraint_type):
    """Edge-deletion invariant property check P(G) from Madeira et al. Algorithm 2."""
    if constraint_type == "tree":
        return has_no_cycles(G)
    elif constraint_type == "lobster":
        return has_lobster_components(G)
    elif constraint_type == "planar":
        is_planar, _ = nx.check_planarity(G)
        return is_planar
    elif constraint_type == "bipartite":
        return nx.is_bipartite(G)
    else:
        raise ValueError(f"Unknown constraint_type: {constraint_type}")


def hybrid_projector(W_prob, constraint_type="tree", num_users=None, shuffle_edges=True):
    """
    Baseline Projector (Madeira et al., Algorithm 2):
    Samples candidate edges from W_prob, shuffles uniformly at random, and greedily
    inserts each edge iff it preserves the edge-deletion invariant property P(G).
    """
    N = W_prob.shape[0]
    discrete_W = torch.zeros((N, N), dtype=torch.float32)

    # 1. Sample candidate edges independently via Bernoulli(W_prob)
    probs = W_prob.detach().cpu()
    rand_mat = torch.rand((N, N))
    candidate_edges = []
    for i in range(N):
        for j in range(i + 1, N):
            if constraint_type == "bipartite" and num_users is not None:
                if (i < num_users) == (j < num_users):
                    continue
            if rand_mat[i, j] < probs[i, j]:
                candidate_edges.append((i, j))

    # 2. Uniformly random order (Madeira et al. Algorithm 2, Line 4)
    if shuffle_edges:
        random.shuffle(candidate_edges)

    # 3. Single-pass greedy insertion preserving P(G)
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for u, v in candidate_edges:
        G.add_edge(u, v)
        if is_valid_edge_addition(G, constraint_type):
            discrete_W[u, v] = discrete_W[v, u] = 1.0
        else:
            G.remove_edge(u, v)

    return discrete_W