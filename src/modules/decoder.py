import torch
import torch.nn as nn

# decoding complex values back into numerical values useful for prediction
class LaplaceDecoder(nn.Module):
    def __init__(self, hidden_dim, output_dim=1):
        super(LaplaceDecoder, self).__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh()
        )
        
        self.reconstruction_layer = nn.Linear(32 + 1, output_dim)
        
    def forward(self, memory, t_target):
        context = memory[:, -1, :]
        latent_context = self.mlp(context)
        
        predictions = []
        for i in range(t_target.size(1)):
            t_val = t_target[:, i].unsqueeze(1)
            combined = torch.cat([latent_context, t_val], dim=1)
            pred = self.reconstruction_layer(combined)
            predictions.append(pred)
            
        return torch.cat(predictions, dim=1)