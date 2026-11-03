import torch
import pandas as pd
import os

def clean_retailrocket(csv_path="data/events.csv", subset_size=100):
    """
    Loads RetailRocket events, isolates a dense subset of users and items, 
    and builds a continuous bipartite adjacency matrix.
    """
    print(f"Loading {csv_path}...")
    # Columns: timestamp, visitorid, event, itemid, transactionid
    df = pd.read_csv(csv_path)
    
    # 1. Isolate the most active users and most popular items to ensure a dense network
    top_users = df['visitorid'].value_counts().index[:subset_size]
    top_items = df['itemid'].value_counts().index[:subset_size]
    
    filtered_df = df[df['visitorid'].isin(top_users) & df['itemid'].isin(top_items)]
    
    # 2. Build the Bipartite Adjacency Matrix (Users + Items)
    num_nodes = subset_size * 2
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    
    user_mapping = {u: i for i, u in enumerate(top_users)}
    item_mapping = {item: i + subset_size for i, item in enumerate(top_items)}
    
    print("Mapping interactions to continuous tensor...")
    for _, row in filtered_df.iterrows():
        u_idx = user_mapping[row['visitorid']]
        i_idx = item_mapping[row['itemid']]
        
        # We assign 1.0 for any interaction to establish the strict bipartite edge
        adjacency[u_idx, i_idx] = 1.0
        adjacency[i_idx, u_idx] = 1.0
        
    # 3. Save the final target blueprint
    os.makedirs("outputs", exist_ok=True)
    save_path = "outputs/ecommerce_benchmark.pt"
    torch.save(adjacency, save_path)
    
    print(f"Bipartite matrix saved to {save_path}")
    print(f"Total Nodes: {num_nodes} ({subset_size} users, {subset_size} items)")
    print(f"Total Interactions (Edges) in subset: {len(filtered_df)}")
    
    return adjacency