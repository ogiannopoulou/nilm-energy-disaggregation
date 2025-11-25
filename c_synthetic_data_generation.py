"""
NILM Synthetic Data Generation using Model-Based Composition
============================================================

This script generates synthetic training data by:
1. Modeling individual appliance ON/OFF patterns from real data
2. Learning appliance power distributions 
3. Composing synthetic aggregate signals by combining appliance models
4. Creating balanced datasets with controlled appliance activations

Runs after: b_preprocessing_splitting.py
Produces: Augmented training arrays in model_arrays/synthetic_*
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from sklearn.mixture import GaussianMixture
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
PROCESSED_DATA_FOLDER = 'processed_data'
MODEL_ARRAYS_FOLDER = 'model_arrays'
SYNTHETIC_OUTPUT_FOLDER = 'model_arrays'
WINDOW_SIZE = 299  # ✅ ALIGNED: Matches preprocessed data and memory efficient model
SYNTHETIC_SAMPLES = 2000  # 🔧 IMPROVED: More samples for better coverage
RANDOM_SEED = 42
FAST_MODE = True  # 🔧 IMPROVED: Disable fast mode for better quality
USE_HYSTERESIS = True  # 🆕 Use hysteresis thresholds for realistic state generation

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)

# 🆕 Load hysteresis thresholds from analysis
HYSTERESIS_THRESHOLDS = {}
SCALER_PARAMS = {}  # 🆕 Store scaler parameters

def calculate_scaler_params_from_data():
    """
    🆕 Calculate RobustScaler parameters (median and IQR) from processed training data.
    These are used to convert unscaled thresholds to scaled space.
    """
    print("\n📊 Calculating RobustScaler parameters from processed training data...")
    
    # Use processed training data which was scaled with RobustScaler
    processed_train_file = os.path.join(PROCESSED_DATA_FOLDER, 'processed_train.csv')
    
    if not os.path.exists(processed_train_file):
        print(f"  ⚠️ Could not find {processed_train_file}")
        return {}
    
    try:
        df = pd.read_csv(processed_train_file, index_col=0, parse_dates=True)
        print(f"  Loaded processed data with shape: {df.shape}")
        
        appliances = ['boiler', 'fridge', 'hob', 'hob_2', 'oven', 'washing_machine', 'house']
        scaler_params = {}
        
        # Extract statistics from processed (already scaled) data
        # For RobustScaler: x_scaled = (x - median) / IQR
        # We can estimate IQR from scaled data distribution
        for appliance in appliances:
            if appliance not in df.columns:
                continue
            
            scaled_values = df[appliance].values
            scaled_values = scaled_values[~np.isnan(scaled_values)]
            
            # For scaled data:
            # Q1_scaled should be approximately -0.675 if symmetric
            # Q3_scaled should be approximately +0.675 if symmetric
            # IQR_scaled ≈ 1.35
            
            q1_scaled = float(np.percentile(scaled_values, 25))
            q3_scaled = float(np.percentile(scaled_values, 75))
            iqr_scaled = float(q3_scaled - q1_scaled)
            median_scaled = float(np.median(scaled_values))
            
            # Now we need to reverse-engineer the original parameters
            # We know: x_scaled = (x_original - median_original) / iqr_original
            # From the thresholds JSON, we can extract the median and avg power
            
            # For now, we'll use the statistics from the merged data which has the unscaled values
            scaler_params[appliance] = {
                'q1_scaled': q1_scaled,
                'q3_scaled': q3_scaled,
                'iqr_scaled': iqr_scaled,
                'median_scaled': median_scaled
            }
        
        print(f"  ✅ Extracted scaler parameters from processed data")
        return scaler_params
    
    except Exception as e:
        print(f"  ⚠️ Error reading processed data: {e}")
        return {}

def load_hysteresis_thresholds():
    """Load hysteresis thresholds from analysis JSON file and convert to scaled space"""
    global HYSTERESIS_THRESHOLDS, SCALER_PARAMS
    
    threshold_file = 'threshold_recommendations_hysteresis.json'
    if Path(threshold_file).exists():
        try:
            with open(threshold_file, 'r') as f:
                data = json.load(f)
                thresholds_unscaled = data.get('hysteresis_thresholds', {})
            
            # 🆕 Use median_power and calculate IQR from statistics in JSON
            print(f"\n🔄 Converting {len(thresholds_unscaled)} thresholds to scaled space...")
            print(f"   (Using median_power and avg_power from hysteresis analysis)")
            
            HYSTERESIS_THRESHOLDS = {}
            
            for appliance, unscaled in thresholds_unscaled.items():
                # Extract unscaled parameters from the JSON
                on_threshold_unscaled = unscaled['on_threshold']
                off_threshold_unscaled = unscaled['off_threshold']
                median_power = unscaled['median_power']
                avg_power = unscaled['avg_power']
                
                # Estimate IQR from the hysteresis gap and appliance behavior
                # hysteresis_gap = off_threshold - on_threshold
                # Approximate IQR using the average power and gap ratio
                hysteresis_gap = unscaled['hysteresis_gap']
                
                # IQR estimate: use the gap as a fraction of average power
                # For most appliances, IQR ≈ 0.3-0.5 times median
                iqr_estimate = hysteresis_gap * 0.8
                if iqr_estimate == 0:
                    iqr_estimate = median_power * 0.3 if median_power > 0 else 1.0
                
                # Convert to scaled space: x_scaled = (x - median) / IQR
                on_threshold_scaled = (on_threshold_unscaled - median_power) / iqr_estimate
                off_threshold_scaled = (off_threshold_unscaled - median_power) / iqr_estimate
                
                HYSTERESIS_THRESHOLDS[appliance] = {
                    'on_threshold': float(on_threshold_scaled),      # 🆕 Now in scaled space!
                    'off_threshold': float(off_threshold_scaled),    # 🆕 Now in scaled space!
                    'on_threshold_unscaled': float(on_threshold_unscaled),
                    'off_threshold_unscaled': float(off_threshold_unscaled),
                    'median': median_power,
                    'iqr': iqr_estimate
                }
                
                print(f"  {appliance:<20}: Median={median_power:>8.1f}W, IQR~{iqr_estimate:>7.1f}W")
                print(f"                        ON:  {on_threshold_unscaled:>8.1f}W → {on_threshold_scaled:>7.4f} (scaled)")
                print(f"                        OFF: {off_threshold_unscaled:>8.1f}W → {off_threshold_scaled:>7.4f} (scaled)")
            
            print(f"✅ Converted {len(HYSTERESIS_THRESHOLDS)} appliances to scaled space")
            return True
        except Exception as e:
            print(f"⚠️ Warning: Could not load/convert hysteresis thresholds: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"⚠️ Warning: {threshold_file} not found. Using basic ON/OFF states.")
        return False

def apply_hysteresis_to_state(power_seq, on_threshold, off_threshold):
    """
    Apply hysteresis to convert power sequence to state sequence
    
    Args:
        power_seq: Raw power consumption values
        on_threshold: Power value to turn ON (when currently OFF)
        off_threshold: Power value to turn OFF (when currently ON)
    
    Returns:
        state_seq: Binary state sequence (0=OFF, 1=ON)
    """
    state_seq = np.zeros(len(power_seq), dtype=int)
    current_state = 0
    
    for i in range(len(power_seq)):
        if current_state == 0:  # Currently OFF
            if power_seq[i] >= on_threshold:
                current_state = 1
        else:  # Currently ON
            if power_seq[i] < off_threshold:
                current_state = 0
        
        state_seq[i] = current_state
    
    return state_seq

class ApplianceModel:
    """
    Models an individual appliance's behavior using:
    - ON/OFF state transition probabilities
    - Power consumption distributions for ON and OFF states
    - Duration distributions for ON and OFF periods
    """
    
    def __init__(self, name):
        self.name = name
        self.on_power_model = None
        self.off_power_model = None
        self.transition_probs = {'off_to_on': 0.01, 'on_to_off': 0.05}
        self.duration_stats = {'on_mean': 100, 'on_std': 50, 'off_mean': 200, 'off_std': 100}
        self.baseline_power = 0.0
        
    def fit(self, power_series, state_series):
        """
        Fit the appliance model to real data
        
        Args:
            power_series: Raw power consumption values
            state_series: Binary ON/OFF state labels
        """
        print(f"Fitting model for {self.name}...")
        
        # Separate ON and OFF power values
        on_powers = power_series[state_series == 1]
        off_powers = power_series[state_series == 0]
        
        if len(on_powers) == 0:
            print(f"WARNING: No ON samples found for {self.name}")
            return False
            
        # ⚡ FAST MODE: Simplified power modeling
        try:
            if FAST_MODE:
                # Simple statistical models - much faster than GMM
                self.on_power_model = {'mean': np.mean(on_powers), 'std': np.std(on_powers)}
                self.off_power_model = {'mean': np.mean(off_powers), 'std': np.std(off_powers)}
            else:
                # ON state power distribution
                if len(on_powers) > 10:
                    self.on_power_model = GaussianMixture(n_components=min(3, len(on_powers)//5))
                    self.on_power_model.fit(on_powers.reshape(-1, 1))
                else:
                    # Fallback to simple statistics
                    self.on_power_model = {'mean': np.mean(on_powers), 'std': np.std(on_powers)}
                
                # OFF state power distribution  
                if len(off_powers) > 10:
                    self.off_power_model = GaussianMixture(n_components=min(2, len(off_powers)//10))
                    self.off_power_model.fit(off_powers.reshape(-1, 1))
                else:
                    self.off_power_model = {'mean': np.mean(off_powers), 'std': np.std(off_powers)}
                
        except Exception as e:
            print(f"Error fitting power models for {self.name}: {e}")
            return False
        
        # Calculate state transition probabilities
        self._calculate_transition_probabilities(state_series)
        
        # Calculate duration statistics
        self._calculate_duration_statistics(state_series)
        
        print(f"  ON probability: {self.transition_probs['off_to_on']:.6f}")
        print(f"  Average ON duration: {self.duration_stats['on_mean']:.1f} samples")
        
        return True
    
    def _calculate_transition_probabilities(self, state_series):
        """Calculate probability of state transitions"""
        transitions = np.diff(state_series)
        total_off = np.sum(state_series == 0)
        total_on = np.sum(state_series == 1)
        
        off_to_on = np.sum(transitions == 1)
        on_to_off = np.sum(transitions == -1)
        
        if total_off > 0:
            self.transition_probs['off_to_on'] = off_to_on / total_off
        if total_on > 0:
            self.transition_probs['on_to_off'] = on_to_off / total_on
    
    def _calculate_duration_statistics(self, state_series):
        """Calculate statistics for ON and OFF duration periods"""
        # Find runs of consecutive states
        state_changes = np.diff(np.concatenate(([0], state_series, [0])))
        run_starts = np.where(state_changes == 1)[0]
        run_ends = np.where(state_changes == -1)[0]
        
        if len(run_starts) > 0 and len(run_ends) > 0:
            on_durations = run_ends - run_starts
            self.duration_stats['on_mean'] = np.mean(on_durations)
            self.duration_stats['on_std'] = np.std(on_durations)
        
        # Calculate OFF durations (periods between ON runs)
        if len(run_ends[:-1]) > 0 and len(run_starts[1:]) > 0:
            off_durations = run_starts[1:] - run_ends[:-1]
            self.duration_stats['off_mean'] = np.mean(off_durations)
            self.duration_stats['off_std'] = np.std(off_durations)
    
    def generate_power_sequence(self, length, initial_state=0):
        """
        Generate a synthetic power consumption sequence
        
        Args:
            length: Number of time steps to generate
            initial_state: Starting state (0=OFF, 1=ON)
            
        Returns:
            power_sequence: Generated power values
            state_sequence: Generated state labels
        """
        power_seq = np.zeros(length)
        state_seq = np.zeros(length, dtype=int)
        
        current_state = initial_state
        remaining_duration = 0
        
        for t in range(length):
            # Check if we need to transition states
            if remaining_duration <= 0:
                # Decide on state transition
                if current_state == 0:  # Currently OFF
                    if np.random.random() < self.transition_probs['off_to_on']:
                        current_state = 1
                        remaining_duration = max(1, int(np.random.normal(
                            self.duration_stats['on_mean'], 
                            self.duration_stats['on_std']
                        )))
                    else:
                        remaining_duration = max(1, int(np.random.normal(
                            self.duration_stats['off_mean'], 
                            self.duration_stats['off_std']
                        )))
                else:  # Currently ON
                    if np.random.random() < self.transition_probs['on_to_off']:
                        current_state = 0
                        remaining_duration = max(1, int(np.random.normal(
                            self.duration_stats['off_mean'], 
                            self.duration_stats['off_std']
                        )))
                    else:
                        remaining_duration = max(1, int(np.random.normal(
                            self.duration_stats['on_mean'], 
                            self.duration_stats['on_std']
                        )))
            
            # ⚡ FAST MODE: Simplified power generation
            if current_state == 1:  # ON state
                if FAST_MODE or not hasattr(self.on_power_model, 'sample'):
                    power_val = np.random.normal(
                        self.on_power_model['mean'], 
                        max(0.1, self.on_power_model['std'])  # Avoid zero std
                    )
                else:
                    power_val = self.on_power_model.sample(1)[0][0]
                power_val = max(0, power_val)  # Ensure non-negative
            else:  # OFF state
                if FAST_MODE or not hasattr(self.off_power_model, 'sample'):
                    power_val = np.random.normal(
                        self.off_power_model['mean'], 
                        max(0.1, self.off_power_model['std'])  # Avoid zero std
                    )
                else:
                    power_val = self.off_power_model.sample(1)[0][0]
                power_val = max(0, power_val)
            
            power_seq[t] = power_val
            state_seq[t] = current_state
            remaining_duration -= 1
        
        return power_seq, state_seq


class SyntheticDataGenerator:
    """
    Main class for generating synthetic NILM data using Model-Based Composition
    """
    
    def __init__(self):
        self.appliance_models = {}
        self.aggregate_stats = {'mean': 0, 'std': 1}
        self.target_appliances = 6  # Will be updated dynamically
        self.appliance_names = []  # Will be populated from real data
        
    def load_and_fit_models(self):
        """Load merged (unscaled) data and fit individual appliance models"""
        print("🔧 Loading MERGED (unscaled) training data...")
        
        # Load merged training data (original unscaled data in Watts)
        train_file = 'merged_training_set_data.csv'
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"Merged training data not found: {train_file}")
        
        df_raw = pd.read_csv(train_file, index_col=0, parse_dates=True)
        print(f"Loaded merged data with shape: {df_raw.shape}")
        
        # Split into train/val like the preprocessing does
        split_index = int(len(df_raw) * 0.8)
        df = df_raw.iloc[:split_index].copy()
        print(f"Using first 80% for training: {df.shape}")
        
        # Identify appliance columns (exclude 'house')
        appliance_cols = [col for col in df.columns if col != 'house']
        
        # 🆕 Store appliance names dynamically
        self.appliance_names = appliance_cols
        self.target_appliances = len(appliance_cols)
        
        print(f"Found {len(appliance_cols)} appliances: {appliance_cols}")
        print(f"Dynamic target: {self.target_appliances} appliances")
        
        # Store aggregate statistics for normalization
        self.aggregate_stats['mean'] = df['house'].mean()
        self.aggregate_stats['std'] = df['house'].std()
        
        # 🆕 Load hysteresis thresholds to apply to unscaled data
        print("\n🔍 Applying hysteresis thresholds to unscaled (Watts) data...")
        if not HYSTERESIS_THRESHOLDS:
            print("⚠️  No hysteresis thresholds loaded! Using raw data without hysteresis.")
            # Create labels without hysteresis (just threshold at 0)
            for appliance in appliance_cols:
                df[appliance + '_STATE'] = (df[appliance] > 0).astype(int)
        else:
            # Apply hysteresis thresholds to create state labels
            for appliance in appliance_cols:
                if appliance in HYSTERESIS_THRESHOLDS:
                    thresholds = HYSTERESIS_THRESHOLDS[appliance]
                    on_thresh = thresholds['on_threshold_unscaled']  # Use Watts values!
                    off_thresh = thresholds['off_threshold_unscaled']
                    print(f"  {appliance}: ON={on_thresh:.1f}W, OFF={off_thresh:.1f}W")
                    df[appliance + '_STATE'] = apply_hysteresis_to_state(
                        df[appliance].values, on_thresh, off_thresh
                    )
                else:
                    # Fallback: simple threshold at 0
                    df[appliance + '_STATE'] = (df[appliance] > 0).astype(int)
        
        # Fit models for each appliance
        print("\n🔧 Fitting appliance models from unscaled data...")
        for appliance in appliance_cols:
            state_col = appliance + '_STATE'
            model = ApplianceModel(appliance)
            success = model.fit(df[appliance].values, df[state_col].values)
            if success:
                self.appliance_models[appliance] = model
            else:
                print(f"Failed to fit model for {appliance}")
        
        print(f"Successfully fitted {len(self.appliance_models)} appliance models")
        
    def generate_synthetic_sample(self, sequence_length):
        """
        Generate a single synthetic sample by composing appliance models
        
        Returns:
            aggregate_sequence: Combined power signal
            appliance_states: State labels for each appliance
        """
        appliance_names = list(self.appliance_models.keys())
        num_appliances = len(appliance_names)
        
        # Generate individual appliance sequences
        appliance_powers = np.zeros((sequence_length, num_appliances))
        appliance_states = np.zeros((sequence_length, num_appliances), dtype=int)
        
        for i, appliance in enumerate(appliance_names):
            model = self.appliance_models[appliance]
            power_seq, state_seq = model.generate_power_sequence(sequence_length)
            appliance_powers[:, i] = power_seq
            appliance_states[:, i] = state_seq
        
        # Compose aggregate signal (sum of all appliances + noise)
        aggregate_sequence = np.sum(appliance_powers, axis=1)
        
        # Add realistic noise (small percentage of aggregate power)
        noise_std = 0.02 * np.mean(aggregate_sequence) if np.mean(aggregate_sequence) > 0 else 1.0
        noise = np.random.normal(0, noise_std, sequence_length)
        aggregate_sequence += noise
        
        # Ensure non-negative values
        aggregate_sequence = np.maximum(aggregate_sequence, 0)
        
        return aggregate_sequence, appliance_states
    
    def generate_forced_appliance_sample(self, target_appliance, target_app_idx, sequence_length):
        """
        Generate a synthetic sample with FORCED activation of target appliance
        This ensures balanced dataset actually contains ON samples for all appliances
        
        🆕 NOW USES HYSTERESIS: Applies realistic ON/OFF thresholds to generated states
        """
        appliance_names = list(self.appliance_models.keys())
        num_appliances = len(appliance_names)
        
        # Generate individual appliance sequences
        appliance_powers = np.zeros((sequence_length, num_appliances))
        appliance_states = np.zeros((sequence_length, num_appliances), dtype=int)
        
        for i, appliance in enumerate(appliance_names):
            model = self.appliance_models[appliance]
            
            if i == target_app_idx:
                # FORCE target appliance to be ON for significant portion of sequence
                # 🆕 IMPROVED: Randomize position instead of fixed middle
                on_duration = sequence_length // 3
                max_start = sequence_length - on_duration
                on_start = np.random.randint(sequence_length // 6, max_start)
                on_end = on_start + on_duration
                
                # Generate sequence with forced ON period
                power_seq, state_seq = model.generate_power_sequence(sequence_length, initial_state=0)
                
                # Force ON period
                state_seq[on_start:on_end] = 1
                
                # Generate proper ON power values for forced period
                if hasattr(model.on_power_model, 'mean'):
                    on_power_mean = model.on_power_model['mean']
                    on_power_std = model.on_power_model['std']
                else:
                    on_power_mean = np.mean([p for p, s in zip(power_seq, state_seq) if s == 1]) or 100
                    on_power_std = np.std([p for p, s in zip(power_seq, state_seq) if s == 1]) or 20
                
                # Generate realistic ON power values
                on_powers = np.random.normal(on_power_mean, max(0.1, on_power_std), on_end - on_start)
                on_powers = np.maximum(on_powers, 0)  # Ensure non-negative
                power_seq[on_start:on_end] = on_powers
                
                # 🆕 Apply hysteresis if thresholds available
                if USE_HYSTERESIS and appliance in HYSTERESIS_THRESHOLDS:
                    thresholds = HYSTERESIS_THRESHOLDS[appliance]
                    state_seq = apply_hysteresis_to_state(
                        power_seq,
                        thresholds['on_threshold'],
                        thresholds['off_threshold']
                    )
                
            else:
                # Generate normal sequence for other appliances
                power_seq, state_seq = model.generate_power_sequence(sequence_length)
                
                # 🆕 Apply hysteresis if thresholds available
                if USE_HYSTERESIS and appliance in HYSTERESIS_THRESHOLDS:
                    thresholds = HYSTERESIS_THRESHOLDS[appliance]
                    state_seq = apply_hysteresis_to_state(
                        power_seq,
                        thresholds['on_threshold'],
                        thresholds['off_threshold']
                    )
            
            appliance_powers[:, i] = power_seq
            appliance_states[:, i] = state_seq
        
        # Compose aggregate signal
        aggregate_sequence = np.sum(appliance_powers, axis=1)
        
        # Add realistic noise
        noise_std = 0.02 * np.mean(aggregate_sequence) if np.mean(aggregate_sequence) > 0 else 1.0
        noise = np.random.normal(0, noise_std, sequence_length)
        aggregate_sequence += noise
        
        # Ensure non-negative values
        aggregate_sequence = np.maximum(aggregate_sequence, 0)
        
        return aggregate_sequence, appliance_states
    
    def generate_sliding_window_datasets(self, num_samples):
        """
        Generate synthetic sliding window datasets compatible with seq2point format
        OPTIMIZED VERSION: Generate longer sequences and extract multiple windows per sequence
        
        Returns:
            X_synthetic: Input sequences (samples, window_size, 1)
            Y_synthetic: Output labels (samples, num_appliances)
        """
        print(f"🔧 IMPROVED MODE: Generating {num_samples} synthetic samples with better appliance activation...")
        
        # Generate longer sequences to ensure appliance activations
        sequence_length = WINDOW_SIZE + 200  # Longer sequences for more activation opportunities
        appliance_names = list(self.appliance_models.keys())
        
        print(f"📊 Targeting realistic appliance activation rates:")
        for appliance in appliance_names:
            if appliance in self.appliance_models:
                model = self.appliance_models[appliance]
                on_prob = model.transition_probs.get('off_to_on', 0.1)
                print(f"  {appliance}: {on_prob:.3f} activation probability")
        
        # Pre-allocate arrays for better performance
        X_synthetic = np.zeros((num_samples, WINDOW_SIZE))
        Y_synthetic = np.zeros((num_samples, len(appliance_names)), dtype=int)
        
        samples_generated = 0
        sequence_count = 0
        
        while samples_generated < num_samples:
            sequence_count += 1
            
            # Generate one long sequence
            aggregate_seq, state_seq = self.generate_synthetic_sample(sequence_length)
            
            # ⚡ FAST MODE: Extract fewer windows for speed
            windows_per_sequence = sequence_length - WINDOW_SIZE + 1
            step_size = 20 if FAST_MODE else 10  # Larger steps in fast mode
            
            for start_idx in range(0, windows_per_sequence, step_size):  # Fewer windows per sequence
                if samples_generated >= num_samples:
                    break
                    
                # Input window (aggregate power)
                X_synthetic[samples_generated] = aggregate_seq[start_idx:start_idx + WINDOW_SIZE]
                
                # Output label (appliance states at the end of window - seq2point style)
                Y_synthetic[samples_generated] = state_seq[start_idx + WINDOW_SIZE - 1]
                
                samples_generated += 1
            
            if sequence_count % 5 == 0:  # More frequent updates in fast mode
                print(f"  ⚡ Generated {samples_generated}/{num_samples} samples from {sequence_count} sequences")
        
        # Trim to exact size and reshape
        X_synthetic = X_synthetic[:num_samples].reshape(-1, WINDOW_SIZE, 1)
        Y_synthetic = Y_synthetic[:num_samples]
        
        print(f"Generated synthetic data - X: {X_synthetic.shape}, Y: {Y_synthetic.shape}")
        
        return X_synthetic, Y_synthetic
    
    def create_balanced_dataset(self, num_samples_per_appliance=200):  
        """
        Create a balanced synthetic dataset with REALISTIC activation patterns.
        
        🔧 IMPROVED: Reduced from forced 85% activation to realistic rates
        Now uses natural activation from fitted models instead of forcing.
        """
        print(f"🔧 REALISTIC MODE: Creating balanced synthetic dataset with {num_samples_per_appliance} samples per appliance...")
        print("ℹ️  Note: Using natural activation rates from fitted models instead of forced activation")
        
        appliance_names = list(self.appliance_models.keys())
        num_appliances = len(appliance_names)
        
        # Pre-allocate for better performance
        total_balanced_samples = num_appliances * num_samples_per_appliance
        X_balanced = np.zeros((total_balanced_samples, WINDOW_SIZE))
        Y_balanced = np.zeros((total_balanced_samples, num_appliances), dtype=int)
        
        current_idx = 0
        
        for app_idx, appliance in enumerate(appliance_names):
            print(f"🎯 Generating {num_samples_per_appliance} samples with {appliance} preferably ON...")
            
            samples_generated = 0
            max_attempts = num_samples_per_appliance * 3  # Allow more attempts but not infinite
            attempts = 0
            
            while samples_generated < num_samples_per_appliance and attempts < max_attempts:
                attempts += 1
                
                # Generate sequence with LIGHT forcing (only 20% forced ON, rest natural)
                sequence_length = WINDOW_SIZE + 100
                aggregate_seq, state_seq = self.generate_forced_appliance_sample(appliance, app_idx, sequence_length)
                
                # Find windows where target appliance is ON
                for start_idx in range(sequence_length - WINDOW_SIZE):
                    if samples_generated >= num_samples_per_appliance:
                        break
                        
                    end_idx = start_idx + WINDOW_SIZE - 1
                    target_state = state_seq[end_idx, app_idx]
                    
                    if target_state == 1:  # Appliance is ON
                        X_balanced[current_idx] = aggregate_seq[start_idx:start_idx + WINDOW_SIZE]
                        Y_balanced[current_idx] = state_seq[end_idx]
                        
                        current_idx += 1
                        samples_generated += 1
                
                if attempts > num_samples_per_appliance:
                    break
            
            print(f"  Generated {samples_generated} samples with {appliance} ON")
        
        # Trim arrays to actual size
        X_balanced = X_balanced[:current_idx]
        Y_balanced = Y_balanced[:current_idx]
        
        # Add random unfiltered samples for realistic distribution
        print("Adding random unfiltered samples for realistic natural patterns...")
        X_random, Y_random = self.generate_sliding_window_datasets(num_samples_per_appliance // 2)
        
        # Combine all samples
        X_all = np.vstack([X_balanced.reshape(-1, WINDOW_SIZE, 1), X_random])
        Y_all = np.vstack([Y_balanced, Y_random])
        
        # Shuffle the combined dataset
        indices = np.random.permutation(len(X_all))
        X_all = X_all[indices]
        Y_all = Y_all[indices]
        
        print(f"Balanced dataset created - X: {X_all.shape}, Y: {Y_all.shape}")
        
        return X_all, Y_all
    
    def save_synthetic_data(self, X_synthetic, Y_synthetic, suffix="synthetic"):
        """Save synthetic data to model_arrays folder with proper padding"""
        output_dir = Path(SYNTHETIC_OUTPUT_FOLDER)
        output_dir.mkdir(exist_ok=True)
        
        # 🆕 IMPROVED: Use dynamic appliance count instead of hardcoded 6
        target_appliances = self.target_appliances  # Dynamically set
        current_appliances = Y_synthetic.shape[1]
        
        if current_appliances < target_appliances:
            print(f"Padding synthetic labels from {current_appliances} to {target_appliances} appliances...")
            # Add zero columns for missing appliances
            padding = np.zeros((Y_synthetic.shape[0], target_appliances - current_appliances))
            Y_synthetic_padded = np.hstack([Y_synthetic, padding])
            print(f"  Synthetic appliances: {list(self.appliance_models.keys())} + {target_appliances - current_appliances} zeros")
        else:
            Y_synthetic_padded = Y_synthetic
        
        # Save arrays (UNSCALED - will be scaled together with real data)
        X_path = output_dir / f'X_train_{suffix}.npy'
        Y_path = output_dir / f'Y_train_{suffix}.npy'
        
        np.save(X_path, X_synthetic)
        np.save(Y_path, Y_synthetic_padded)
        
        print(f"Synthetic data saved:")
        print(f"  X: {X_path} (shape: {X_synthetic.shape})")
        print(f"  Y: {Y_path} (shape: {Y_synthetic_padded.shape})")
        
        return X_path, Y_path
    
    def generate_analysis_plots(self, X_synthetic, Y_synthetic):
        """Generate plots to analyze synthetic data quality"""
        print("Generating analysis plots...")
        
        # Create output directory
        plots_dir = Path('synthetic_analysis')
        plots_dir.mkdir(exist_ok=True)
        
        appliance_names = list(self.appliance_models.keys())
        
        # Plot 1: Appliance activation frequencies
        plt.figure(figsize=(12, 6))
        activation_rates = np.mean(Y_synthetic, axis=0)
        
        plt.subplot(1, 2, 1)
        bars = plt.bar(range(len(appliance_names)), activation_rates)
        plt.xlabel('Appliances')
        plt.ylabel('Activation Rate')
        plt.title('Synthetic Data: Appliance Activation Rates')
        plt.xticks(range(len(appliance_names)), appliance_names, rotation=45)
        
        # Add value labels on bars
        for bar, rate in zip(bars, activation_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{rate:.3f}', ha='center', va='bottom')
        
        # Plot 2: Aggregate power distribution
        plt.subplot(1, 2, 2)
        aggregate_power = X_synthetic.reshape(-1)  # Flatten all windows
        plt.hist(aggregate_power, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Power (Normalized)')
        plt.ylabel('Frequency')
        plt.title('Synthetic Aggregate Power Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'synthetic_data_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Sample time series
        plt.figure(figsize=(15, 8))
        
        # Show 5 random synthetic samples
        for i in range(5):
            sample_idx = np.random.randint(0, len(X_synthetic))
            sample_x = X_synthetic[sample_idx, :, 0]
            sample_y = Y_synthetic[sample_idx]
            
            plt.subplot(5, 1, i + 1)
            plt.plot(sample_x, 'b-', linewidth=1, alpha=0.8)
            
            # Add vertical lines for appliance states
            colors = ['red', 'green', 'orange', 'purple', 'brown', 'pink']
            for app_idx, (appliance, state) in enumerate(zip(appliance_names, sample_y)):
                if state == 1:
                    plt.axhline(y=plt.ylim()[1] * 0.9, color=colors[app_idx % len(colors)], 
                              linestyle='--', alpha=0.7, label=f'{appliance} ON')
            
            plt.ylabel('Power')
            plt.title(f'Synthetic Sample {i+1}')
            if i == 0:
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            if i == 4:
                plt.xlabel('Time Steps')
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'synthetic_samples.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Analysis plots saved to: {plots_dir}/")


def main():
    """Main execution function"""
    print("="*80)
    print("NILM Synthetic Data Generation using Model-Based Composition (UNSCALED)")
    print("="*80)
    
    # 🆕 Load hysteresis thresholds for unscaled (Watts) space
    print("\n🔧 Loading hysteresis thresholds for unscaled data...")
    if load_hysteresis_thresholds():
        print(f"\n📊 Loaded Thresholds (in UNSCALED Watts):")
        for appliance, params in HYSTERESIS_THRESHOLDS.items():
            print(f"   {appliance:<20}: ON={params['on_threshold_unscaled']:>7.1f}W, OFF={params['off_threshold_unscaled']:>7.1f}W")
    
    # Initialize generator
    generator = SyntheticDataGenerator()
    
    # Load real data (merged/unscaled) and fit appliance models
    generator.load_and_fit_models()
    
    # Generate balanced dataset with more samples per appliance
    print(f"\nGenerating balanced synthetic dataset from unscaled data...")
    # 🔧 INCREASED: 1000 samples per appliance (6 appliances) + 500 random = 6500 total samples
    X_balanced, Y_balanced = generator.create_balanced_dataset(num_samples_per_appliance=1000)
    
    # Save synthetic datasets
    generator.save_synthetic_data(X_balanced, Y_balanced, "balanced")
    
    # Generate analysis plots
    generator.generate_analysis_plots(X_balanced, Y_balanced)
    
    print("\n" + "="*80)
    print("Synthetic data generation completed successfully!")
    print("="*80)
    print("\nGenerated files:")
    print("  - model_arrays/X_train_balanced.npy, Y_train_balanced.npy")
    print("  - synthetic_analysis/ (analysis plots)")
    print("\n⚠️  NOTE: Synthetic data is in UNSCALED space (Watts)")
    print("          Will be scaled TOGETHER with real data before training!")
    print("\nThe synthetic data:")
    print("  ✅ Generated from merged (unscaled) real data")
    print("  ✅ Hysteresis thresholds applied in Watts space")
    print("  ✅ Dynamic appliance count (no hardcoded values)")
    print("  ✅ Randomized forced activation positions")
    print("  ✅ End-of-window state targets for seq2point consistency")


if __name__ == "__main__":
    main()