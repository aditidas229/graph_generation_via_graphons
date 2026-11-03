import torch
import networkx as nx

def hybrid_projector(W_prob, num_users):
    """
    Intercepts Bernoulli sampling. Rejects edges that violate bipartite partitions
    or introduce active cycles.
    """
    N = W_prob.shape[0]
    discrete_W = torch.zeros((N, N))
    
    # We use a NetworkX graph to efficiently track cycles as we build
    G_tracker = nx.Graph()
    G_tracker.add_nodes_from(range(N))
    
    for i in range(N):
        for j in range(i + 1, N):
            # 1. Partition Check: Reject if User-to-User or Item-to-Item
            is_user_user = (i < num_users) and (j < num_users) # Bipartite graph is built as [[users x 50], [items x 50]] <- if i <= 50, it's a user, else item
            is_item_item = (i >= num_users) and (j >= num_users)
            if is_user_user or is_item_item:
                continue 
                
            # 2. Cycle Check: If a path already exists between i and j, 
            # adding an edge between them would create a closed loop.
            if nx.has_path(G_tracker, i, j):
                continue
                
            # 3. If it passes both safeguards, flip the coin
            prob = W_prob[i, j].item()
            if torch.rand(1).item() < prob:
                # Accept the edge
                discrete_W[i, j] = 1.0
                discrete_W[j, i] = 1.0
                G_tracker.add_edge(i, j)
                
    return discrete_W