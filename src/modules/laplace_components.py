import torch
import torch.nn as nn

# for making complex calculations
class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(ComplexLinear, self).__init__()
        self.fc_re = nn.Linear(in_features, out_features)
        self.fc_im = nn.Linear(in_features, out_features)
        
    def forward(self, z):
        real = z.real
        imag = z.imag
        out_re = self.fc_re(real) - self.fc_im(imag)
        out_im = self.fc_re(imag) + self.fc_im(real)
        
        return torch.complex(out_re, out_im)

# get latent space (complex) representation
class LaplaceRepresentation(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super(LaplaceRepresentation, self).__init__()
        self.context_mapper = nn.Linear(latent_dim, hidden_dim)
        self.complex_mlp = nn.Sequential(
            ComplexLinear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            ComplexLinear(hidden_dim, hidden_dim),
            nn.Tanh(),
            ComplexLinear(hidden_dim, 1)
        )
        
    def forward(self, s, latent_z):
        bs, time, terms = s.shape
        ctx = self.context_mapper(latent_z)
        ctx = ctx.unsqueeze(1).unsqueeze(1).expand(bs, time, terms, -1)
        ctx = torch.complex(ctx, torch.zeros_like(ctx))
        s_input = s.unsqueeze(-1)
        
        model_input = torch.cat([s_input, ctx], dim=-1)
        out = self.complex_mlp(model_input)
        
        return out.squeeze(-1)