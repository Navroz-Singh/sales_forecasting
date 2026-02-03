import torch
from torch.utils.data import Dataset
import numpy as np

#simpple dataset data extraction
class WalmartSalesDataset(Dataset):
    def __init__(self, df, seq_len, pred_len, mode='train', split_ratios=(0.7, 0.15, 0.15)):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.sequences = []
        
        stores = df['store'].unique() #keep only unique values
        feature_cols = ['weekly_sales', 'day_of_week', 'month', 'isholiday', 'ma_4', 'ema', 't']
        
        #sliding window for all stores
        for store in stores:
            store_data = df[df['store'] == store][feature_cols].values
            n_samples = len(store_data)
            
            train_idx = int(n_samples * split_ratios[0])
            val_idx = int(n_samples * (split_ratios[0] + split_ratios[1]))
            
            if mode == 'train':
                data_slice = store_data[:train_idx]
            elif mode == 'val':
                data_slice = store_data[train_idx - seq_len : val_idx] 
            else:
                data_slice = store_data[val_idx - seq_len :]
                
            for i in range(len(data_slice) - seq_len - pred_len + 1):
                x = data_slice[i : i + seq_len]
                y = data_slice[i + seq_len : i + seq_len + pred_len, 0]
                t_target = data_slice[i + seq_len : i + seq_len + pred_len, 6]
                self.sequences.append((x, y, t_target))
                
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        x, y, t_target = self.sequences[idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(t_target, dtype=torch.float32)
        )