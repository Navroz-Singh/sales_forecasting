import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import Config
from src.data_preprocessing import load_and_preprocess
from src.dataset import WalmartSalesDataset
from src.model import LaplaceSalesNet
from src.utils import save_checkpoint, apply_spectral_norm
import numpy as np
import time

def train():
    cfg = Config()
    torch.manual_seed(42)
    df, scaler = load_and_preprocess(cfg.DATA_PATH) #prepreocessing data
    train_dataset = WalmartSalesDataset(df, cfg.SEQ_LEN, cfg.PRED_LEN, mode='train')
    val_dataset = WalmartSalesDataset(df, cfg.SEQ_LEN, cfg.PRED_LEN, mode='val')
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, drop_last=True)
    model = LaplaceSalesNet(cfg).to(cfg.DEVICE)
    
    if cfg.USE_SPECTRAL_NORM:
        model.apply(apply_spectral_norm)
        
    # used adam optmizer
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=cfg.GAMMA)
    mse_criterion = nn.MSELoss()

    print("training starting")
    best_val_loss = float('inf')
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0
        start_time = time.time()
        
        for i, (x, y, t_target) in enumerate(train_loader):
            x = x.to(cfg.DEVICE)
            y = y.to(cfg.DEVICE)
            t_target = t_target.to(cfg.DEVICE)
            
            optimizer.zero_grad() # reset gradient to zero
            preds = model(x, t_target)
            loss = mse_criterion(preds, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            total_loss += loss.item()
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y, t_target in val_loader:
                x, y, t_target = x.to(cfg.DEVICE), y.to(cfg.DEVICE), t_target.to(cfg.DEVICE)
                preds = model(x, t_target)
                val_loss += mse_criterion(preds, y).item()
        
        val_loss /= len(val_loader)
        scheduler.step()
        
        elapsed = time.time() - start_time
        print(f"epoch {epoch+1}/{cfg.EPOCHS} | train Loss: {total_loss/len(train_loader):.5f} | val Loss: {val_loss:.5f} | time: {elapsed:.1f}s")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, cfg.MODEL_SAVE_PATH)
            print(">> saved best model")

if __name__ == "__main__":
    train()