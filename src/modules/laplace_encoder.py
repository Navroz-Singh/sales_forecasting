import torch
import torch.nn as nn

# encoding time-series data into linear and relu sequentail layers
class NeuralLaplaceEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(NeuralLaplaceEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        
    def forward(self, x):
        z = self.net(x)
        return z