import torch
import numpy as np

# simple laplace param points (get latent space points) and ilt functions


def get_laplace_param_points(batch_size, time_points, n_terms, max_freq, device):
    sigma = 2.5
    omega = torch.linspace(-max_freq, max_freq, n_terms, device=device)
    s = torch.complex(torch.tensor(sigma, device=device), omega)
    s = s.unsqueeze(0).unsqueeze(0).expand(batch_size, time_points.size(1), n_terms)
    
    return s

def inverse_laplace_transform(F_s, time_points, n_terms, max_freq):
    
    device = time_points.device
    sigma = 2.5
    omega = torch.linspace(-max_freq, max_freq, n_terms, device=device)
    d_omega = (2 * max_freq) / (n_terms - 1)
    s = torch.complex(torch.tensor(sigma, device=device), omega)
    s = s.view(1, 1, -1)
    
    t = time_points.unsqueeze(-1)
    integrand = F_s * torch.exp(s * t)
    integral = torch.sum(integrand, dim=-1) * d_omega
    output = (1.0 / (2 * np.pi)) * torch.real(integral)
    
    return output