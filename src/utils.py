import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
import os

def apply_spectral_norm(module):
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        for k, hook in module._forward_pre_hooks.items():
            if "SpectralNorm" in str(type(hook)):
                return module
        return spectral_norm(module)
    return module

def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(path, model, optimizer=None):
    if not os.path.exists(path):
        return None
    checkpoint = torch.load(path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint