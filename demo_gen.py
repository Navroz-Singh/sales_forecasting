import pandas as pd
import os

def create_demo_file():
    # Paths
    data_dir = 'data'
    output_dir = 'demo_data'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Reading raw data...")
    try:
        stores = pd.read_csv(f'{data_dir}/stores.csv')
        train = pd.read_csv(f'{data_dir}/train.csv')
        features = pd.read_csv(f'{data_dir}/features.csv')
    except FileNotFoundError:
        print("Error: Ensure stores.csv, train.csv, and features.csv are in the 'data' folder.")
        return

    # Merge to create a "Rich" dataset (Sales + Context)
    print("Merging data...")
    df = pd.merge(train, stores, on='Store', how='left')
    df = pd.merge(df, features, on=['Store', 'Date'], how='left')
    
    # Clean up duplicate Holiday columns if they exist
    if 'IsHoliday_x' in df.columns:
        df['IsHoliday'] = df['IsHoliday_x']
        df.drop(columns=['IsHoliday_x', 'IsHoliday_y'], inplace=True)
        
    # SELECT SUBSET FOR DEMO
    # We will pick Store 1, Dept 1 as the primary demo case
    # We take the first 100 rows to ensure we have enough history + future targets
    print("Extracting subset (Store 1, Dept 1)...")
    subset = df[(df['Store'] == 1) & (df['Dept'] == 1)].head(150)
    
    # Save raw values (The app will handle normalization!)
    output_path = f'{output_dir}/demo_input.csv'
    subset.to_csv(output_path, index=False)
    
    print(f"✅ Success! Demo file saved to: {output_path}")
    print(f"You can now drag and drop '{output_path}' into the web app.")

if __name__ == "__main__":
    create_demo_file()