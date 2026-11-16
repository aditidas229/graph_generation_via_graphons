import torch
import torch.nn as nn

class LowRankGraphonGenerator(nn.Module):
    def __init__(self, num_nodes, embedding_dim=4):
        super().__init__()
        # Z: trainable matrix of latent features for each node
        self.Z = nn.Parameter(torch.randn(num_nodes, embedding_dim)) # initialize with random numbers
        
    def forward(self):
        # 1. Compute raw similarity scores (Z * Z^T)
        raw_scores = torch.matmul(self.Z, self.Z.T)
        
        # 2. Apply sigmoid to convert into probabilities
        W = torch.sigmoid(raw_scores)
        
        return W

class MLPGraphonGenerator(nn.Module):
    def __init__(self, num_nodes, embedding_dim=4, hidden_dim=16):
        super().__init__()
        # 1. Same trainable latent features as low-rank generator
        self.Z = nn.Parameter(torch.randn(num_nodes, embedding_dim))

        # 2. Add small MLP to replace dot-product math
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize final bias negative so W starts sparse (~0.07) rather than flat 0.50
        nn.init.constant_(self.mlp[-1].bias, -2.5)
        
    def forward(self):
        combined_features = self.Z.unsqueeze(1) * self.Z.unsqueeze(0)
        W = torch.sigmoid(self.mlp(combined_features)).squeeze(-1)
        return W