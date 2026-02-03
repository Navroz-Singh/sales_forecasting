import torch
import torch.nn as nn
from .modules.time_aware_transformer import TimeAwareTransformer
from .modules.laplace_components import LaplaceRepresentation
from .modules.laplace_utils import get_laplace_param_points, inverse_laplace_transform

class LaplaceSalesNet(nn.Module):
    def __init__(self, config):
        super(LaplaceSalesNet, self).__init__()
        self.config = config
        # first layer uses time aware transformer
        self.encoder = TimeAwareTransformer(
            input_dim=config.INPUT_DIM,
            d_model=config.TRANSFORMER_HIDDEN,
            nhead=config.TRANSFORMER_HEADS,
            num_layers=config.TRANSFORMER_LAYERS,
            dropout=config.DROPOUT
        )
        self.to_latent = nn.Linear(config.TRANSFORMER_HIDDEN, config.LATENT_DIM)  #converts time based points to latent space
        self.laplace_rep = LaplaceRepresentation(
            latent_dim=config.LATENT_DIM, 
            hidden_dim=64
        )
        
    #forward layer, simple deep learning
    def forward(self, x, t_target):
        t_history = x[:, :, -1:] 
        enc_out = self.encoder(x, t_history)
        context = enc_out[:, -1, :] 
        z = self.to_latent(context)
        s_points = get_laplace_param_points(
            batch_size=x.size(0),
            time_points=t_target,
            n_terms=self.config.ILT_RECONSTRUCTION_TERMS,
            max_freq=self.config.MAX_FREQ_S,
            device=x.device
        )
        F_s = self.laplace_rep(s_points, z)
        #in final layer, convert latent space back (complex values) back to numerical time-based values
        predictions = inverse_laplace_transform(
            F_s=F_s,
            time_points=t_target,
            n_terms=self.config.ILT_RECONSTRUCTION_TERMS,
            max_freq=self.config.MAX_FREQ_S
        )
        
        return predictions