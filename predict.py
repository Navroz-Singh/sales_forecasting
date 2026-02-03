import argparse
import torch
import numpy as np
import pandas as pd
from config import Config
from src.model import LaplaceSalesNet
from src.data_preprocessing import load_and_preprocess
from src.utils import load_checkpoint

#preidction function
def predict(store_id, weeks):
    cfg = Config()
    print("looading data")
    df, scaler = load_and_preprocess(cfg.DATA_PATH)
    store_df = df[df['store'] == store_id].copy()
    if store_df.empty:
        print(f"Error: Store ID {store_id} not found.")
        return

    # columsn
    feature_cols = ['weekly_sales', 'day_of_week', 'month', 'isholiday', 'ma_4', 'ema', 't']
    last_sequence = store_df[feature_cols].values[-cfg.SEQ_LEN:]
    x = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0).to(cfg.DEVICE)
    last_t = last_sequence[-1, -1]
    avg_step = (store_df['t'].iloc[-1] - store_df['t'].iloc[0]) / len(store_df)
    future_t = [last_t + (i+1)*avg_step for i in range(weeks)]
    t_target = torch.tensor(future_t, dtype=torch.float32).unsqueeze(0).to(cfg.DEVICE)  #convert numpy to torch tensor (float32)

    print("loading model...")
    model = LaplaceSalesNet(cfg).to(cfg.DEVICE)
    checkpoint = load_checkpoint(cfg.MODEL_SAVE_PATH, model)
    
    if checkpoint is None:
        print("Error: No trained model found. Run train.py first.")
        return
        
    model.eval()
    with torch.no_grad():
        preds_norm = model(x, t_target).cpu().squeeze().numpy()
    dummy = np.zeros((len(preds_norm), 3))
    dummy[:, 0] = preds_norm
    preds_real = scaler.inverse_transform(dummy)[:, 0]
    
    print(f"\n --- forecast for store {store_id} (next {weeks} weeks) ---")
    for i, val in enumerate(preds_real):
        print(f"Week {i+1}: ${val:,.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LaplaceSalesNet inference")
    parser.add_argument("--store_id", type=int, default=1, help="store id to predict for")
    parser.add_argument("--weeks", type=int, default=4, help="number of weeks to forecast")
    
    args = parser.parse_args()
    predict(args.store_id, args.weeks)