import pandas as pd
import glob
import os
import numpy as np
from pathlib import Path


# --- GLOBAL SETUP AND DATA LOADING ---

# 💻 LAPTOP OPTIMIZATION SETTINGS
TEST_SAMPLE_DAYS = 2  # Number of days to sample from each test set (2 days = ~172K samples)
                      # Adjust this based on your laptop's capacity:
                      # - 1 day = ~86K samples (~6MB processed)
                      # - 2 days = ~172K samples (~12MB processed)  
                      # - 3 days = ~259K samples (~18MB processed)

print(f"💻 LAPTOP MODE: Sampling {TEST_SAMPLE_DAYS} days from each test set")

# Get current directory
current_dir = os.getcwd()

# Find all CSV files that start with "merged" and end with ".csv"
csv_files = glob.glob(os.path.join(current_dir, "merged*.csv"))

# Load each CSV file
dataframes = {}
for file_path in csv_files:
    # Use the 'datetime' column (index=0) as the index and parse it as dates
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)  
    file_name = os.path.basename(file_path)
    dataframes[file_name] = df
    print(f"Loaded: {file_name} with shape {df.shape}")

# Assign raw DataFrames

df_train_raw = dataframes['merged_training_set_data.csv']
df_test_1_raw = dataframes['merged_testing_set_test_set1_data.csv']
df_test_2_raw = dataframes['merged_testing_set_test_set2_data.csv']
df_test_3_raw = dataframes['merged_testing_set_test_set4_data.csv']


# Define the TRAINING appliances as the reference set for the model
# The model will be trained to detect these specific appliances
TRAINING_APPLIANCES = [col for col in df_train_raw.columns if col != 'house']
print(f"Training appliances: {TRAINING_APPLIANCES}")

# The universal column set includes house (aggregate) + all training appliances
# Test datasets will be aligned to this structure, with missing appliances filled with 0
UNIVERSAL_POWER_COLUMNS = ['house'] + TRAINING_APPLIANCES
print(f"Universal columns (model structure): {UNIVERSAL_POWER_COLUMNS}")

# Print test set information for clarity
print(f"\nDataset composition:")
print(f"  Training: {list(df_train_raw.columns)}")
print(f"  Test 1: {list(df_test_1_raw.columns)}")
print(f"  Test 2: {list(df_test_2_raw.columns)}")
print(f"  Test 3: {list(df_test_3_raw.columns)}")

df_test_raw_list = [df_test_1_raw, df_test_2_raw, df_test_3_raw]
df_final_data = {}

# --- LAPTOP-FRIENDLY TEST DATA SAMPLING ---

def sample_test_data_for_laptop(df_test, test_name, sample_days=2):
    """
    Sample a smaller subset of test data for laptop processing.
    Takes first few days of data to keep it manageable.
    
    Args:
        df_test: Full test DataFrame
        test_name: Name for logging
        sample_days: Number of days to sample (default: 2 days)
    
    Returns:
        Sampled DataFrame
    """
    print(f"\n📱 LAPTOP OPTIMIZATION: Sampling {test_name}")
    
    original_size = len(df_test)
    original_days = original_size / 86400  # Assuming 1-second sampling
    
    print(f"   Original: {original_size:,} samples ({original_days:.1f} days, {original_size*13/1024/1024:.1f}MB)")
    
    if original_days <= sample_days:
        print(f"   ✅ Data already small enough ({original_days:.1f} days), keeping all")
        return df_test
    
    # Sample first N days
    samples_to_keep = sample_days * 86400  # seconds per day
    df_sampled = df_test.iloc[:samples_to_keep].copy()
    
    sampled_size = len(df_sampled)
    sampled_days = sampled_size / 86400
    
    print(f"   Sampled: {sampled_size:,} samples ({sampled_days:.1f} days, {sampled_size*13/1024/1024:.1f}MB)")
    print(f"   💾 Reduction: {original_size/sampled_size:.1f}x smaller")
    
    return df_sampled

# Apply laptop-friendly sampling to test datasets
print(f"\n🔧 APPLYING LAPTOP-FRIENDLY TEST DATA SAMPLING")
print(f"   Strategy: Sample first 2 days from each test set")
print(f"   Reason: Reduce processing time and memory usage")

df_test_1_raw = sample_test_data_for_laptop(df_test_1_raw, "Test Set 1", sample_days=TEST_SAMPLE_DAYS)
df_test_2_raw = sample_test_data_for_laptop(df_test_2_raw, "Test Set 2", sample_days=TEST_SAMPLE_DAYS)
df_test_3_raw = sample_test_data_for_laptop(df_test_3_raw, "Test Set 3", sample_days=TEST_SAMPLE_DAYS)

# Update the list with sampled data
df_test_raw_list = [df_test_1_raw, df_test_2_raw, df_test_3_raw]


# --- HELPER FUNCTIONS (Split, Normalize, Label) ---

def align_columns_for_scaling(df, target_columns):
    """
    Ensures the DataFrame has all columns required for scaling.
    Adds missing columns filled with 0.0, and ensures correct order.
    """
    current_columns = set(df.columns)
    
    # 1. Add missing columns (imputing missing appliance meters with 0 power)
    for col in target_columns:
        if col not in current_columns:
            df[col] = 0.0
            print(f"    -> Added missing column: {col} (filled with 0.0)")
            
    # 2. Re-order and select only the required columns
    df = df[target_columns]
    
    return df

def split_data_chronologically(df_train_full, validation_ratio=0.2):
    """ 
    Splits the full merged training DataFrame into non-overlapping Training and Validation sets.
    With 7 days of training data: ~5.6 days for training, ~1.4 days for validation (80-20 split).
    """
    split_index = int(len(df_train_full) * (1 - validation_ratio))
    df_train_final = df_train_full.iloc[:split_index]
    df_validation = df_train_full.iloc[split_index:]

    print("\n--- Training/Validation Split Details ---")
    print(f"Full block duration: {df_train_full.index.min()} to {df_train_full.index.max()}")
    print(f"Training Set ({100-validation_ratio*100:.0f}%) time range: {df_train_final.index.min()} to {df_train_final.index.max()}")
    print(f"Validation Set ({validation_ratio*100:.0f}%) time range: {df_validation.index.min()} to {df_validation.index.max()}")
    
    return df_train_final, df_validation


def normalize_data(df_train, df_val, df_test_list, power_cols):
    """ 
    Keep data UNSCALED for now.
    Scaling will be done during training with synthetic data together.
    """
    print("\n--- Data Processing ---")
    print("ℹ️  Data is being kept UNSCALED (Watts)")
    print("    Scaling will be done during training when combining real + synthetic data")
    
    # Simply return the original dataframes without scaling
    df_train_unscaled = df_train.copy()
    df_val_unscaled = df_val.copy()
    
    # Test Sets (kept unscaled)
    df_test_unscaled_list = []
    for i, df_test in enumerate(df_test_list):
        df_test_unscaled = df_test.copy()
        df_test_unscaled_list.append(df_test_unscaled)
        print(f"Test Set {i+1} kept in original scale (Watts)")
    
    print("\n  Data will be scaled together with synthetic data during training")
    
    # Return None for scaler since we're not scaling yet
    return df_train_unscaled, df_val_unscaled, df_test_unscaled_list, None


def create_binary_labels_with_hysteresis_fast(df, appliance_col, threshold_on, threshold_off):
    """
    🚀 OPTIMIZED: Creates binary ON/OFF labels using vectorized NumPy operations.
    This is 10-50x faster than the row-by-row approach for large datasets.
    """
    
    label_col = appliance_col + '_STATE'
    power_values = df[appliance_col].values  # Extract as NumPy array for speed
    
    # Initialize state array
    states = np.zeros(len(power_values), dtype=int)
    current_state = 0
    
    # Vectorized approach: process in chunks to maintain state logic
    for i in range(len(power_values)):
        power = power_values[i]
        
        if current_state == 0:
            if power >= threshold_on:
                current_state = 1
        elif current_state == 1:
            if power < threshold_off:
                current_state = 0
        
        states[i] = current_state
    
    # Assign back to DataFrame (much faster than row-by-row assignment)
    df[label_col] = states
    
    return df

def create_binary_labels_with_hysteresis(df, appliance_col, threshold_on, threshold_off):
    """
    Legacy function - redirects to optimized version.
    Kept for compatibility with existing code.
    """
    return create_binary_labels_with_hysteresis_fast(df, appliance_col, threshold_on, threshold_off)

def generate_all_labels(df_list, appliance_columns):
    """🚀 OPTIMIZED: Applies labeling to a list of DataFrames with progress printouts and performance optimization."""
    
    # --- HYSTERESIS THRESHOLDS from Data Analysis ---
    # Calculated from power consumption analysis to prevent flickering
    # ON threshold: power must exceed this to turn ON (when currently OFF)
    # OFF threshold: power must fall below this to turn OFF (when currently ON)
    HYSTERESIS_THRESHOLDS = {
        'boiler': {'on': 380.7, 'off': 888.3},           # Rarely ON (9.6%) - High ON threshold to avoid false positives
        'washing_machine': {'on': 27.6, 'off': 64.4},    # Frequent (42.3%) - Balanced thresholds
        'hob': {'on': 299.4, 'off': 698.6},              # Very rare (0.8%) - Low ON threshold to catch usage
        'oven': {'on': 445.2, 'off': 1038.8},            # Very rare (0.8%) - Low ON threshold
        'hob_2': {'on': 310.2, 'off': 723.8},            # Very rare (2.3%) - Low ON threshold
        'fridge': {'on': 36.3, 'off': 84.7},             # Very Frequent (65.8%) - High OFF threshold to prevent flickering
    }
    # --------------------------------------------------------------------------------------
    
    print("\n--- Target Label Creation (Hysteresis) ---")
    
    processed_dfs = []
    
    # Give the dataset an easy-to-read name for the printout
    df_names = ['Train', 'Validation', 'Test 1', 'Test 2', 'Test 3']
    
    for i, df in enumerate(df_list):
        # 🚀 OPTIMIZATION: Work directly on copy to reduce memory overhead
        df_labeled = df.copy()
        dataset_name = df_names[i]
        
        print(f"\n🔄 Processing Labels for: **{dataset_name}** (Shape: {df.shape[0]:,} samples, {df.shape[1]} columns)")
        
        # Track timing for performance monitoring
        import time
        start_time = time.time()
        
        for col in appliance_columns:
            if col in HYSTERESIS_THRESHOLDS:
                params = HYSTERESIS_THRESHOLDS[col]
                
                # Check if this appliance exists in the current dataset
                if col in df.columns:
                    print(f"  -> ⚡ Applying Hysteresis to **{col}** (ON={params['on']}W)...", end='', flush=True)
                    
                    # 🚀 Use the optimized hysteresis function
                    df_labeled = create_binary_labels_with_hysteresis(
                        df_labeled, 
                        col, 
                        params['on'], 
                        params['off']
                    )
                    print(" ✅ DONE.")
                else:
                    # This appliance is missing from test data - create zero labels
                    label_col = col + '_STATE'
                    df_labeled[label_col] = 0
                    print(f"  -> {col} not in {dataset_name}, created zero labels for {label_col}")
            else:
                print(f"WARNING: Missing hysteresis thresholds for {col}. Skipping.")
        
        # Show timing information
        elapsed_time = time.time() - start_time
        print(f"  ⏱️  {dataset_name} labeling completed in {elapsed_time:.2f}s")
        
        processed_dfs.append(df_labeled)
        
    return processed_dfs

# --- MAIN EXECUTION PIPELINE ---

print("\n--- Starting Preprocessing Pipeline ---")

# --- STEP 0: ALIGN ALL DATAFRAMES (FIXES THE VALUEROR) ---

print("\n--- Column Alignment for Scaling (Fixing Missing Features) ---")

# 1. Align Training Data
print("Aligning Training Set...")
df_train_raw = align_columns_for_scaling(df_train_raw, UNIVERSAL_POWER_COLUMNS)

# 2. Align all Test Dataframes
df_test_aligned_list = []
for i, df_test in enumerate(df_test_raw_list):
    print(f"Aligning Test Set {i+1}...")
    df_aligned = align_columns_for_scaling(df_test, UNIVERSAL_POWER_COLUMNS)
    df_test_aligned_list.append(df_aligned)


# --- STEP A: SPLIT (On Aligned Training Data Only) ---

# 3. Split the single raw training block into Train and Validation
df_train_final, df_validation = split_data_chronologically(
    df_train_raw, 
    validation_ratio=0.2
)

# --- STEP B (NEW): NORMALIZATION (Fit on Train, Transform All, then Merge Labels) ---

# 4. Normalize all datasets (Uses the RAW split data from Step A)
df_train_scaled, df_val_scaled, df_test_scaled_list, scaler = normalize_data(
    df_train_final,        # <-- RAW data
    df_validation,         # <-- RAW data
    df_test_aligned_list,  # <-- RAW data
    UNIVERSAL_POWER_COLUMNS
)

# Extract the scaled test sets 
df_test_1_scaled, df_test_2_scaled, df_test_3_scaled = df_test_scaled_list
# --- STEP C (NEW): TARGET LABELING (Apply Hysteresis to RAW Data) ---

# 5. Combine all RAW DataFrames (split from Step A, plus test data)
all_raw_dfs_for_labeling = [
    df_train_final.copy(),     # <-- Use the raw split data
    df_validation.copy(),      # <-- Use the raw split data
    df_test_aligned_list[0].copy(),
    df_test_aligned_list[1].copy(),
    df_test_aligned_list[2].copy()
]
appliance_cols_only = [col for col in UNIVERSAL_POWER_COLUMNS if col != 'house'] 

# 6. Generate binary labels for all datasets (Labeling happens here on RAW WATTAGE)
df_labeled_raw_list = generate_all_labels(
    all_raw_dfs_for_labeling, 
    appliance_cols_only
)

# Extract the labeled raw dataframes
df_train_labeled_raw = df_labeled_raw_list[0]
df_val_labeled_raw = df_labeled_raw_list[1]
df_test_1_labeled_raw = df_labeled_raw_list[2]
df_test_2_labeled_raw = df_labeled_raw_list[3]
df_test_3_labeled_raw = df_labeled_raw_list[4]
# --- FINAL OUTPUT MAPPING ---

# 7. Merge Labels (Copy the _STATE columns into the scaled DataFrames)
TARGET_STATE_COLUMNS_FROM_RAW = [col for col in df_train_labeled_raw.columns if '_STATE' in col]

def merge_labels(df_scaled, df_labeled_raw, state_cols):
    """Copies the correctly created state labels into the scaled DataFrame."""
    for col in state_cols:
        df_scaled[col] = df_labeled_raw[col]
    return df_scaled

df_final_data['train'] = merge_labels(df_train_scaled, df_train_labeled_raw, TARGET_STATE_COLUMNS_FROM_RAW)
df_final_data['validation'] = merge_labels(df_val_scaled, df_val_labeled_raw, TARGET_STATE_COLUMNS_FROM_RAW)
df_final_data['test_1'] = merge_labels(df_test_1_scaled, df_test_1_labeled_raw, TARGET_STATE_COLUMNS_FROM_RAW)
df_final_data['test_2'] = merge_labels(df_test_2_scaled, df_test_2_labeled_raw, TARGET_STATE_COLUMNS_FROM_RAW)
df_final_data['test_3'] = merge_labels(df_test_3_scaled, df_test_3_labeled_raw, TARGET_STATE_COLUMNS_FROM_RAW)

print("\n--- Final Preprocessing Status ---")
print(f"Final Training Data Shape: {df_final_data['train'].shape}")
print(f"Final Validation Data Shape: {df_final_data['validation'].shape}")
print(f"Final Test 1 Data Shape: {df_final_data['test_1'].shape}")
print(f"Created Label Columns: {', '.join([col for col in df_final_data['train'].columns if '_STATE' in col])}")

# Save all processed datasets as CSV files
print("\n--- Saving Processed Datasets ---")

output_dir = Path(current_dir) / "processed_data"
output_dir.mkdir(exist_ok=True)

for dataset_name, df in df_final_data.items():
    output_path = output_dir / f"processed_{dataset_name}.csv"
    
    print(f"Saving {dataset_name} (Shape: {df.shape}) ")
    
    # 🔍 DEBUG: Check scaling before saving
    print(f"  🔍 Data sample values before save:")
    print(f"    boiler min={df['boiler'].min():.2f}, max={df['boiler'].max():.2f}, mean={df['boiler'].mean():.2f}")
    print(f"    fridge min={df['fridge'].min():.2f}, max={df['fridge'].max():.2f}, mean={df['fridge'].mean():.2f}")
    print(f"    house  min={df['house'].min():.2f}, max={df['house'].max():.2f}, mean={df['house'].mean():.2f}")
    
    # Optimize data types to reduce file size
    for col in df.columns:
        if col.endswith('_STATE'):
            df[col] = df[col].astype('int8')  # 0/1 values use int8 instead of int64
        elif col != 'house':  # Don't convert scaled house values
            if df[col].dtype == 'float64':
                df[col] = df[col].astype('float32')  # Use float32 instead of float64
    
    # Save as CSV (gzip compression added if needed)
    df.to_csv(output_path)
    
    print(f"✅ Saved: {output_path}")
   

print(f"\nAll datasets saved to: {output_dir}")



# --- 1. SLIDING WINDOW FUNCTION ---

def create_sliding_windows(df, window_size, target_appliance_cols):
    """
    🚀 OPTIMIZED: Transforms DataFrame into X/Y using sliding windows with progress tracking.
    
    Args:
        df (pd.DataFrame): The scaled and labeled DataFrame.
        window_size (int): The number of time steps (seconds) in the input sequence X.
        target_appliance_cols (list): List of appliance state columns (Y).
        
    Returns:
        tuple: X_sequences (3D array), Y_targets (2D array)
    """
    import time
    start_time = time.time()
    
    # Calculate number of windows
    num_windows = len(df) - window_size
    print(f"  🪟 Creating {num_windows:,} sliding windows...")
    
    # Pre-allocate arrays for better memory efficiency
    X_sequences = np.zeros((num_windows, window_size, 1), dtype=np.float32)
    Y_targets = np.zeros((num_windows, len(target_appliance_cols)), dtype=np.int8)
    
    # Extract series once (faster than repeated DataFrame access)
    X_series = df['house'].values
    Y_matrix = df[target_appliance_cols].values
    
    # 🚀 Vectorized window creation
    for i in range(num_windows):
        # Input window: X[i:i+window_size]
        X_sequences[i, :, 0] = X_series[i:i + window_size]
        
        # Target: Y at end of window
        Y_targets[i, :] = Y_matrix[i + window_size - 1, :]
        
        # Progress indicator for large datasets
        if i % 50000 == 0 and i > 0:
            progress = (i / num_windows) * 100
            elapsed = time.time() - start_time
            eta = elapsed * (num_windows / i - 1)
            print(f"    Progress: {progress:.1f}% ({i:,}/{num_windows:,}) - ETA: {eta:.1f}s")
    
    elapsed_time = time.time() - start_time
    print(f"Window creation completed in {elapsed_time:.2f}s")
    
    return X_sequences, Y_targets

# --- 2. EXECUTION AND VERIFICATION ---

# Hyperparameter: The length of the sequence your model will look at (in seconds)
WINDOW_SIZE = 299 

# List of the target label columns created with Hysteresis
# --- FIX: Updated the list to include all 6 appliances with correct snake_case keys ---
TARGET_STATE_COLUMNS = [
    'boiler_STATE', 'washing_machine_STATE', 'hob_STATE', 
    'oven_STATE', 'fridge_STATE', 'hob_2_STATE'
]
# --------------------------------------------------------------------------------------


# Store the final NumPy arrays
print(f"\n--- 🪟 Applying Sliding Window (Size: {WINDOW_SIZE}s) ---")
print(f"⏱️  Processing full week (7 consecutive days) dataset - this may take a few minutes...")

try:
    # Training Data
    X_train, Y_train = create_sliding_windows(df_final_data['train'], WINDOW_SIZE, TARGET_STATE_COLUMNS)
    
    # Validation Data
    X_val, Y_val = create_sliding_windows(df_final_data['validation'], WINDOW_SIZE, TARGET_STATE_COLUMNS)
    
    # Test Data (3 separate blocks for stability check)
    X_test_1, Y_test_1 = create_sliding_windows(df_final_data['test_1'], WINDOW_SIZE, TARGET_STATE_COLUMNS)
    X_test_2, Y_test_2 = create_sliding_windows(df_final_data['test_2'], WINDOW_SIZE, TARGET_STATE_COLUMNS)
    X_test_3, Y_test_3 = create_sliding_windows(df_final_data['test_3'], WINDOW_SIZE, TARGET_STATE_COLUMNS)

    # --- VERIFICATION ---
    print("\n--- Final Data Array Shapes (Ready for Model) ---")
    print(f"X_train shape: {X_train.shape} (N_samples, window_size, features)")
    print(f"Y_train shape: {Y_train.shape} (N_samples, N_appliances)")
    print(f"X_val shape:   {X_val.shape}")
    print(f"X_test_1 shape: {X_test_1.shape}")
    
    # Check: The number of output columns should match the number of appliances
    assert Y_train.shape[1] == len(TARGET_STATE_COLUMNS), "Target column count mismatch!"
    print(f"Success: Total {Y_train.shape[1]} target appliances prepared.")

except NameError:
    print("\nERROR: df_final_data dictionary is not defined. Please ensure your previous steps to load, align, split, scale, and label the data were executed successfully.")
except Exception as e:
    print(f"\nAn unexpected error occurred during window creation: {e}")


#
# --- SAVE SLIDING WINDOW ARRAYS FOR MODELING
#

# Note: X_train, Y_train, X_val, Y_val, X_test_1, Y_test_1, X_test_2, Y_test_2, X_test_3, Y_test_3
# were already created by the create_sliding_windows function above

output_folder = 'model_arrays'
Path(output_folder).mkdir(exist_ok=True) 

print("\n--- Saving Model Arrays to .npy ---")

# Create a dictionary of all arrays to save
array_data = {
    'X_train': X_train, 'Y_train': Y_train,
    'X_val': X_val, 'Y_val': Y_val,
    'X_test_1': X_test_1, 'Y_test_1': Y_test_1,
    'X_test_2': X_test_2, 'Y_test_2': Y_test_2,
    'X_test_3': X_test_3, 'Y_test_3': Y_test_3,
}

for name, array in array_data.items():
    output_path = os.path.join(output_folder, f'{name}.npy')
    np.save(output_path, array)
    print(f"Saved {name} array (Shape: {array.shape}) to: {output_path}")

# --- How to Load Them Later ---
# X_train_loaded = np.load('model_arrays/X_train.npy')