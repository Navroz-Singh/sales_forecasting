
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess(csv_path):
    #pipeline for loading and cleaning data
    print("loading data...")
    df = pd.read_csv(csv_path)
    df.columns = [c.lower() for c in df.columns]
    df['date'] = pd.to_datetime(df['date'])
    df = df.groupby(['store', 'date']).agg({
        'weekly_sales': 'sum',
        'isholiday': 'max'
    }).reset_index()
    df = df.sort_values(['store', 'date']).reset_index(drop=True)
    
    processed_dfs = []
    for store_id, group in df.groupby('store'):
        group = group.copy()
        full_range = pd.date_range(start=group['date'].min(), end=group['date'].max(), freq='W-FRI') #reset every week on friday
        group = group.set_index('date').reindex(full_range)
        group['weekly_sales'] = group['weekly_sales'].ffill()
        group['weekly_sales'] = group['weekly_sales'].interpolate(method='linear')
        group['isholiday'] = group['isholiday'].fillna(False).astype(int)
        group['store'] = store_id
        group = group.reset_index().rename(columns={'index': 'date'})
        group['day_of_week'] = group['date'].dt.dayofweek
        group['month'] = group['date'].dt.month
        t_min = group['date'].min().timestamp()
        t_max = group['date'].max().timestamp()
        group['t'] = (group['date'].apply(lambda x: x.timestamp()) - t_min) / (t_max - t_min + 1e-5)
        group['ma_4'] = group['weekly_sales'].rolling(window=4, min_periods=1).mean()
        group['ema'] = group['weekly_sales'].ewm(alpha=0.5, adjust=False).mean()
        group = group.bfill()  # backward fill for missing values
        
        processed_dfs.append(group)
        
    final_df = pd.concat(processed_dfs, ignore_index=True)
    scaler = MinMaxScaler() # min max scaling to keep values b/w 0 1
    cols_to_scale = ['weekly_sales', 'ma_4', 'ema']
    final_df[cols_to_scale] = scaler.fit_transform(final_df[cols_to_scale])  #first fit then transform values accordingly
    
    print(f"data processed. final shape-> {final_df.shape}")
    return final_df, scaler