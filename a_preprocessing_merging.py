from pathlib import Path
import pandas as pd
import sys

def process_csv_files(directory, target_dates=None):
    """
    Process CSV files for specific dates in the specified directory and its subfolders, 
    and merge them into one DataFrame with a clean single-level index.
    
    Args:
        directory: Directory path to process
        target_dates: List of date strings (YYYY-MM-DD format) to process. 
                     If None, processes all files.
    """
    csv_dir = Path(directory)
    
    if not csv_dir.exists():
        print(f"Directory '{directory}' not found!")
        return None
    
    # CHANGE: Use a dictionary to store single power Series, keyed by appliance name
    all_power_series = {} 
    
    # If target_dates specified, filter for those specific files
    if target_dates:
        print(f"🎯 Processing specific dates: {', '.join(target_dates)}")
        csv_files = []
        for target_date in target_dates:
            date_files = list(csv_dir.rglob(f"{target_date}.csv"))
            csv_files.extend(date_files)
            print(f"   Found {len(date_files)} files for {target_date}")
    else:
        csv_files = list(csv_dir.rglob("*.csv"))
    
    if not csv_files:
        if target_dates:
            print(f"No CSV files found for target dates: {target_dates}")
        else:
            print(f"No CSV files found in '{directory}' or its subfolders")
        return None
    
    print(f"📁 Processing {len(csv_files)} CSV files total")
    
    # Group files by appliance for processing
    appliance_files = {}
    for csv_file in csv_files:
        folder_name = csv_file.parent.name
        if folder_name not in appliance_files:
            appliance_files[folder_name] = []
        appliance_files[folder_name].append(csv_file)
    
    print(f"📊 Found data for {len(appliance_files)} appliances: {', '.join(appliance_files.keys())}")
    
    # Process each appliance's files
    for appliance_name, files in appliance_files.items():
        print(f"   Processing {appliance_name}: {len(files)} files")
        
        appliance_data_list = []
        
        for csv_file in sorted(files):  # Sort to ensure consistent date order
            try:
                # Read CSV file
                df = pd.read_csv(csv_file)
                
                # Convert 'ts' column to datetime and set as index
                df['datetime'] = pd.to_datetime(df['ts'], unit='s')
                df = df.set_index('datetime').drop(columns=['ts'])
                
                # --- MANDATORY FIX: Ensure power data is numeric (float) ---
                df['power'] = pd.to_numeric(df['power'], errors='coerce') 
                
                appliance_data_list.append(df['power'])
                
            except Exception as e:
                print(f"Error processing {csv_file}: {e}")
        
        # Concatenate all days for this appliance
        if appliance_data_list:
            combined_power = pd.concat(appliance_data_list, axis=0)
            all_power_series[appliance_name] = combined_power
            print(f"   ✅ {appliance_name}: {len(combined_power)} total samples")
        else:
            print(f"   ❌ {appliance_name}: No valid data found")
    
    if all_power_series:
        # --- CLEAN CONCATENATION FIX ---
        # Concatenate the dictionary of Series. Keys become clean column names.
        merged_df = pd.concat(all_power_series, axis=1)

        # --- DATA CLEANING AND OUTLIER MANAGEMENT ---
        # 1. Handle NaNs introduced by the merge (minor misalignments) and pd.to_numeric
        merged_df = merged_df.fillna(method='ffill').fillna(0)
        
        # 2. Count and enforce non-negativity
        negative_count = (merged_df < 0).sum().sum()
        if negative_count > 0:
            print(f"Found {negative_count} negative values that were set to 0")
        merged_df[merged_df < 0] = 0
        
        # 3. Clip maximum values
        max_power_limit = 15000
        clipped_count = (merged_df > max_power_limit).sum().sum()
        if clipped_count > 0:
            print(f"Found {clipped_count} values above {max_power_limit}W that were clipped")
        merged_df = merged_df.clip(upper=max_power_limit)
        # 4. Clean column names - split at underscore and keep first part
        new_column_names = {}
        name_counts = {}

        for col in merged_df.columns:
            # Split at underscore before a number
            parts = col.split('_')
            base_name = parts[0]
            for i in range(1, len(parts)):
                if parts[i].isdigit():
                    break
                base_name += '_' + parts[i]
            counter = 1
            if base_name in name_counts:
                name_counts[base_name] = counter + 1
                new_name = f"{base_name}_{name_counts[base_name]}"
            else:
                name_counts[base_name] = 0
                new_name = base_name
            
            new_column_names[col] = new_name

        merged_df = merged_df.rename(columns=new_column_names)
        # Save merged dataframe
        output_path = f"merged_{directory.replace('/', '_')}_data.csv"
        merged_df.to_csv(output_path)
        
        print(f"Merged DataFrame saved to: {output_path}")
        print(f"\nMerged {len(all_power_series)} appliances into one DataFrame")
        print(f"Final DataFrame shape: {merged_df.shape}")
        
        return merged_df
    
    return None

if __name__ == "__main__":

    test_directories = ['testing_set/test_set1', 'testing_set/test_set2', 'testing_set/test_set4']
 
    for directory in test_directories:
        print(f"\n{'='*50}")
        print(f"Processing directory: {directory}")
        print(f"{'='*50}")
        
        result_df = process_csv_files(directory=directory)
        if result_df is not None:
            print(f"\nFirst few rows of merged DataFrame for {directory}:")
            print(result_df.head())

    # Full Week TRAINING DATA: One consecutive week
    # June 1-7, 2025 (7 consecutive days)
    training_days = [
        '2025-06-01',
        '2025-06-02',
        '2025-06-03',
        '2025-06-04',
        '2025-06-05',
        '2025-06-06',
        '2025-06-07',
    ]
    
    training_directories = ['training_set']

    for directory in training_directories:
        print(f"\n{'='*60}")
        print(f"Processing directory: {directory}")
        print(f"Using FULL WEEK training data: {training_days[0]} to {training_days[-1]}")
        print(f"Selected for consecutive 7-day period (June 1-7, 2025)")
        print(f"{'='*60}")
        
        result_df = process_csv_files(directory=directory, target_dates=training_days)
        if result_df is not None:
            print(f"\nFirst few rows of merged DataFrame for {directory}:")
            print(result_df.head())
            print(f"\nFull week training data summary:")
            print(f"  Total samples: {len(result_df):,}")
            print(f"  Duration: {len(result_df) / 86400:.1f} days")
            print(f"  Date range: {result_df.index[0]} to {result_df.index[-1]}")
            
            # Show enhanced activity summary for full week data
            print(f"\n📊 FULL WEEK ACTIVITY SUMMARY:")
            for col in result_df.columns:
                active_samples = (result_df[col] > 0).sum()
                max_power = result_df[col].max()
                activity_rate = (active_samples / len(result_df)) * 100
                print(f"   {col:>15}: {active_samples:>6} active ({activity_rate:>5.2f}%), {max_power:>6.1f}W max")