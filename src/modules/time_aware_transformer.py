import torch
import torch.nn as nn

#time aware transformer which considers the whole trend from start to end to assign weights to different days/weeks
#(more weights to holidays or special ocassions)

class TimeAwareTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, dropout=0.1):
        super(TimeAwareTransformer, self).__init__()
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.time_proj = nn.Linear(1, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, src, t_emb):
        
        x = self.input_proj(src)
        t = self.time_proj(t_emb)
        x = x + t 
        
        output = self.transformer_encoder(x)
        return output