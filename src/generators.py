import torch
import torch.nn as nn

class LowRankGraphonGenerator(nn.Module):
    def __init__(self, num_nodes, embedding_dim=4):
        super().__init__()
        # Z is our trainable matrix of latent features for each node.
        # We initialize it with random numbers.
        self.Z = nn.Parameter(torch.randn(num_nodes, embedding_dim))
        
    def forward(self):
        # 1. Compute raw similarity scores (Z * Z^T)
        raw_scores = torch.matmul(self.Z, self.Z.T)
        
        # 2. Squash into probabilities [0, 1] to form the blueprint W
        W = torch.sigmoid(raw_scores)
        
        return W

class MLPGraphonGenerator(nn.Module):
    def __init__(self, num_nodes, embedding_dim=4, hidden_dim=16):
        super().__init__()
        # 1. Same trainable latent features as Generator A
        self.Z = nn.Parameter(torch.randn(num_nodes, embedding_dim))
        
        # 2. A small MLP to replace the dot-product math
        # Picks up the [embedding_dim] number of raw similarity scores (line 43) > hidden layer > probability
        # E.g., Cell [0, 0] has 4 similarity scores, need to condense that into one while retaining the 'meaning'
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Squashes the final output into a [0, 1] probability
        )
        
    def forward(self):
        # We need to compare every node's features with every other node.
        # We multiply them element-wise to keep the relationships symmetric 
        # (Node A to B should be the same as Node B to A).
        
        # Z.unsqueeze(1) makes it a column, Z.unsqueeze(0) makes it a row.
        # Multiplying creates a 3D grid of shape (num_nodes, num_nodes, embedding_dim)
        # Gives you the raw similarity scores of multiplying node x node
        combined_features = self.Z.unsqueeze(1) * self.Z.unsqueeze(0)
        
        # Pass the grid through the MLP
        # Output shape is (num_nodes, num_nodes, 1)
        W_raw = self.mlp(combined_features)
        
        # Squeeze off that trailing '1' dimension so W is a perfect N x N matrix
        W = W_raw.squeeze(-1)
        
        return W