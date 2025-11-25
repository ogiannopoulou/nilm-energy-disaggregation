import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout, Input, BatchNormalization, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import sys
import os
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
import json
from sklearn.preprocessing import StandardScaler



# Set a random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# --- Configuration and Constants ---
SEQUENCE_LENGTH =  299 # Must match the length used in preprocessing
NUM_EPOCHS = 12      # 🚀 OPTIMIZED: Reduced epochs for faster training
BATCH_SIZE = 512    # Batch size for training
MODEL_ARRAYS_FOLDER = 'model_arrays'  # Data folder created by script b

# 🚀 Hyperparameter-optimized defaults (middle of optimization ranges from script d)
DEFAULT_FILTERS_1 = 24
DEFAULT_FILTERS_2 = 32
DEFAULT_FILTERS_3 = 48
DEFAULT_KERNEL_1 = 9
DEFAULT_KERNEL_2 = 7
DEFAULT_KERNEL_3 = 5
DEFAULT_DENSE_UNITS = 384
DEFAULT_DROPOUT_RATE = 0.2
DEFAULT_LEARNING_RATE = 0.001

# Training modes
TRAINING_MODES = {
    'real': 'Train on real data only',
    'synthetic': 'Train on synthetic data only', 
    'augmented': 'Train on real + synthetic combined data',
    'compare': 'Train all three modes and compare results'
} 

# --- Custom Metrics and Loss (CRITICAL: Must slice y_true) ---

def f1_score(y_true, y_pred):
    """
    Keras F1-Score metric for multi-label binary classification.
    Data from script b is already in correct format: y_true shape [Batch, NumAppliances]
    """
    # Convert probabilities to hard predictions (0 or 1)
    y_pred_binary = tf.cast(tf.greater_equal(y_pred, 0.5), tf.float32)
    y_true = tf.cast(y_true, tf.float32)  # Ensure y_true is float32
    
    # Calculate True Positives, False Positives, False Negatives for all appliances
    tp = tf.reduce_sum(y_true * y_pred_binary, axis=0)
    fp = tf.reduce_sum((1 - y_true) * y_pred_binary, axis=0)
    fn = tf.reduce_sum(y_true * (1 - y_pred_binary), axis=0)

    # Calculate Precision and Recall, avoiding division by zero
    epsilon = tf.keras.backend.epsilon()
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)

    # Calculate F1 per appliance
    f1_per_appliance = 2 * (precision * recall) / (precision + recall + epsilon)
    
    # Calculate Macro F1 (average F1 score across all appliances)
    macro_f1 = tf.reduce_mean(f1_per_appliance)
    return macro_f1


# --- Model Definition ---

def build_seq2point_model(input_shape, num_appliances, 
                         n_filters_1=DEFAULT_FILTERS_1,
                         n_filters_2=DEFAULT_FILTERS_2,
                         n_filters_3=DEFAULT_FILTERS_3,
                         kernel_size_1=DEFAULT_KERNEL_1,
                         kernel_size_2=DEFAULT_KERNEL_2,
                         kernel_size_3=DEFAULT_KERNEL_3,
                         dense_units=DEFAULT_DENSE_UNITS,
                         dropout_rate=DEFAULT_DROPOUT_RATE):
    """🚀 Improved Seq2Point CNN - 4 Conv layers with BatchNorm (balanced: better than 3-layer, still lightweight)"""
    
    input_layer = Input(shape=input_shape, name='aggregate_input')

    # 4 Convolutional layers with BatchNormalization (improved receptive field + deeper feature learning)
    print("🚀 Using IMPROVED BALANCED architecture (4 Conv layers + BatchNorm)")
    print(f"   Filters: [{n_filters_1}, {int(n_filters_2*1.25)}, {int(n_filters_3*1.33)}, {int(n_filters_3*1.67)}]")
    print(f"   Kernels: [11, 9, 7, 5] (increased from [9, 7, 5] for better NILM signal detection)")
    
    # Conv layer 1: Larger kernel to capture broader patterns
    conv1 = Conv1D(filters=n_filters_1, kernel_size=11, activation='relu', padding='valid')(input_layer)
    conv1 = BatchNormalization()(conv1)
    conv1 = Dropout(dropout_rate * 0.5)(conv1)  # Lighter dropout early
    
    # Conv layer 2: Medium kernel
    conv2 = Conv1D(filters=int(n_filters_2*1.25), kernel_size=9, activation='relu', padding='valid')(conv1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Dropout(dropout_rate * 0.5)(conv2)
    
    # Conv layer 3: Refined features
    conv3 = Conv1D(filters=int(n_filters_3*1.33), kernel_size=7, activation='relu', padding='valid')(conv2)
    conv3 = BatchNormalization()(conv3)
    conv3 = Dropout(dropout_rate)(conv3)
    
    # Conv layer 4: Fine details (new layer!)
    conv4 = Conv1D(filters=int(n_filters_3*1.67), kernel_size=5, activation='relu', padding='valid')(conv3)
    conv4 = BatchNormalization()(conv4)
    conv4 = Dropout(dropout_rate)(conv4)
    
    # Global Average Pooling (better than Flatten for capturing important features)
    pool = GlobalAveragePooling1D()(conv4)
    
    # Dense layers (restructured for efficiency)
    dense1 = Dense(dense_units, activation='relu')(pool)
    dense1 = BatchNormalization()(dense1)
    dense1 = Dropout(dropout_rate)(dense1)
    
    # Additional dense layer for more feature refinement
    dense2 = Dense(int(dense_units * 0.5), activation='relu')(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Dropout(dropout_rate * 0.5)(dense2)
    
    # Output layer
    output_layer = Dense(num_appliances, activation='sigmoid', name='appliance_states')(dense2)
    
    model = Model(inputs=input_layer, outputs=output_layer)
    return model

# --- Data Loading Functions ---

def load_real_data(fast_mode=True, scale=True):
    """Load real training data with optional sampling for faster training and scaling"""
    print("Loading real training data...")
    
    try:
        X_train = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'X_train.npy'))
        Y_train = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'Y_train.npy'))
        X_val = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'X_val.npy'))
        Y_val = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'Y_val.npy'))
        
        # 🚀 USE ALL TRAINING data 
        if fast_mode:
            train_size = len(X_train)  # Use ALL data instead of sampling
            val_size = len(X_val)
            
            # Random sampling to maintain data distribution
            train_indices = np.random.choice(len(X_train), train_size, replace=False)
            val_indices = np.random.choice(len(X_val), val_size, replace=False)
            
            X_train = X_train[train_indices]
            Y_train = Y_train[train_indices]
            X_val = X_val[val_indices]
            Y_val = Y_val[val_indices]
            
            print(f"Sampled data - Train: {X_train.shape}, Val: {X_val.shape}")
            print(f"   Training will be SLOW?! with all the training data!")
        else:
            print(f"Real data loaded - Train: {X_train.shape}, Val: {X_val.shape}")
        
        # 🔧 Apply StandardScaler if requested
        if scale:
            print(f"\n🔧 Applying StandardScaler to real data...")
            original_train_shape = X_train.shape
            original_val_shape = X_val.shape
            
            X_train_flat = X_train.reshape(-1, 1)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_flat)
            X_train = X_train_scaled.reshape(original_train_shape)
            
            # Scale validation with same scaler
            X_val_flat = X_val.reshape(-1, 1)
            X_val = scaler.transform(X_val_flat).reshape(original_val_shape)
            
            print(f"  Train - Mean: {X_train.mean():.6f}, Std: {X_train.std():.6f}")
            print(f"  Val   - Mean: {X_val.mean():.6f}, Std: {X_val.std():.6f}")
            
        return X_train, Y_train, X_val, Y_val
        
    except FileNotFoundError as e:
        print(f"ERROR: Real data files not found in {MODEL_ARRAYS_FOLDER}: {e}")
        return None, None, None, None

def load_synthetic_data(dataset_type='balanced', scale=True):
    """Load synthetic data generated by script c and optionally scale it"""
    print(f"Loading synthetic training data ({dataset_type})...")
    
    try:
        X_syn = np.load(os.path.join(MODEL_ARRAYS_FOLDER, f'X_train_{dataset_type}.npy'))
        Y_syn = np.load(os.path.join(MODEL_ARRAYS_FOLDER, f'Y_train_{dataset_type}.npy'))
        
        # Use 80% for training, 20% for validation
        split_idx = int(0.8 * len(X_syn))
        X_train_syn = X_syn[:split_idx]
        Y_train_syn = Y_syn[:split_idx]
        X_val_syn = X_syn[split_idx:]
        Y_val_syn = Y_syn[split_idx:]
        
        print(f"Synthetic data loaded - Train: {X_train_syn.shape}, Val: {X_val_syn.shape}")
        
        # 🔧 Apply StandardScaler if requested (when used alone)
        if scale:
            print(f"\n🔧 Applying StandardScaler to synthetic data...")
            original_train_shape = X_train_syn.shape
            original_val_shape = X_val_syn.shape
            
            X_train_flat = X_train_syn.reshape(-1, 1)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_flat)
            X_train_syn = X_train_scaled.reshape(original_train_shape)
            
            # Scale validation with same scaler
            X_val_flat = X_val_syn.reshape(-1, 1)
            X_val_syn = scaler.transform(X_val_flat).reshape(original_val_shape)
            
            print(f"  Train - Mean: {X_train_syn.mean():.6f}, Std: {X_train_syn.std():.6f}")
            print(f"  Val   - Mean: {X_val_syn.mean():.6f}, Std: {X_val_syn.std():.6f}")
        
        return X_train_syn, Y_train_syn, X_val_syn, Y_val_syn
        
    except FileNotFoundError as e:
        print(f"ERROR: Synthetic data files not found: {e}")
        print("Please run script 'c_synthetic_data_generation.py' first.")
        return None, None, None, None

def create_augmented_dataset():
    """Combine real and synthetic data for augmented training and scale together"""
    print("Creating augmented dataset (real + synthetic)...")
    
    # Load both datasets (UNSCALED)
    X_real, Y_real, X_val_real, Y_val_real = load_real_data()
    X_syn, Y_syn, X_val_syn, Y_val_syn = load_synthetic_data()
    
    if X_real is None or X_syn is None:
        return None, None, None, None
    
    # Check dimension compatibility
    real_appliances = Y_real.shape[1]
    syn_appliances = Y_syn.shape[1]
    
    print(f"Real data appliances: {real_appliances}, Synthetic data appliances: {syn_appliances}")
    
    if real_appliances != syn_appliances:
        print(f"WARNING: Dimension mismatch between real ({real_appliances}) and synthetic ({syn_appliances}) appliances!")
        
        if syn_appliances < real_appliances:
            # Pad synthetic data with zeros for missing appliances
            print(f"Padding synthetic data with {real_appliances - syn_appliances} zero columns...")
            pad_width = ((0, 0), (0, real_appliances - syn_appliances))
            Y_syn_padded = np.pad(Y_syn, pad_width, mode='constant', constant_values=0)
            Y_val_syn_padded = np.pad(Y_val_syn, pad_width, mode='constant', constant_values=0)
            Y_syn = Y_syn_padded
            Y_val_syn = Y_val_syn_padded
            
        elif real_appliances < syn_appliances:
            # Truncate synthetic data to match real data
            print(f"Truncating synthetic data to first {real_appliances} appliances...")
            Y_syn = Y_syn[:, :real_appliances]
            Y_val_syn = Y_val_syn[:, :real_appliances]
        
        print(f"After adjustment - Real: {Y_real.shape}, Synthetic: {Y_syn.shape}")
    
    # Combine training data
    X_train_aug = np.vstack([X_real, X_syn])
    Y_train_aug = np.vstack([Y_real, Y_syn])
    
    # Use real validation data (more reliable for evaluation)
    X_val_aug = X_val_real
    Y_val_aug = Y_val_real
    
    # Shuffle the augmented training set
    indices = np.random.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[indices]
    Y_train_aug = Y_train_aug[indices]
    
    print(f"\n📊 Unscaled data:")
    print(f"  Train: {X_train_aug.shape} ({X_real.shape[0]} real + {X_syn.shape[0]} synthetic)")
    print(f"  Mean: {X_train_aug.mean():.2f}W, Std: {X_train_aug.std():.2f}W")
    
    # 🔧 APPLY StandardScaler to combined dataset
    print(f"\n🔧 Applying StandardScaler to combined data...")
    original_shape = X_train_aug.shape
    X_train_flat = X_train_aug.reshape(-1, 1)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_train_aug = X_train_scaled.reshape(original_shape)
    
    # Scale validation with the same scaler
    X_val_flat = X_val_aug.reshape(-1, 1)
    X_val_aug = scaler.transform(X_val_flat).reshape(X_val_aug.shape)
    
    print(f"  ✅ After scaling:")
    print(f"  Train - Mean: {X_train_aug.mean():.6f}, Std: {X_train_aug.std():.6f}")
    print(f"  Val   - Mean: {X_val_aug.mean():.6f}, Std: {X_val_aug.std():.6f}")
    
    print(f"\n✅ Augmented data created and SCALED")
    print(f"                         Train: {X_train_aug.shape}")
    print(f"                         Val: {X_val_aug.shape} (real validation data)")
    
    return X_train_aug, Y_train_aug, X_val_aug, Y_val_aug

def train_model_with_data(X_train, Y_train, X_val, Y_val, model_name, save_weights=True,
                         n_filters_1=DEFAULT_FILTERS_1,
                         n_filters_2=DEFAULT_FILTERS_2,
                         n_filters_3=DEFAULT_FILTERS_3,
                         kernel_size_1=DEFAULT_KERNEL_1,
                         kernel_size_2=DEFAULT_KERNEL_2,
                         kernel_size_3=DEFAULT_KERNEL_3,
                         dense_units=DEFAULT_DENSE_UNITS,
                         dropout_rate=DEFAULT_DROPOUT_RATE,
                         learning_rate=DEFAULT_LEARNING_RATE):
    """Train a model with given data and hyperparameters"""
    
    if X_train is None:
        return None, None, None
    
    # Determine input shape and number of appliances
    input_shape = X_train.shape[1:]  # (SEQUENCE_LENGTH, 1)
    num_appliances = Y_train.shape[-1]
    
    print(f"\n{'='*60}")
    print(f"Training Model: {model_name}")
    print(f"{'='*60}")
    print(f"Input Shape: {input_shape}, Appliances: {num_appliances}")
    print(f"Training samples: {X_train.shape[0]}, Validation samples: {X_val.shape[0]}")
    print(f"Hyperparameters:")
    print(f"  Filters: [{n_filters_1}, {n_filters_2}, {n_filters_3}]")
    print(f"  Kernels: [{kernel_size_1}, {kernel_size_2}, {kernel_size_3}]")
    print(f"  Dense units: {dense_units}, Dropout: {dropout_rate}, LR: {learning_rate}")
    
    # Build model with specified hyperparameters
    model = build_seq2point_model(input_shape, num_appliances,
                                 n_filters_1=n_filters_1,
                                 n_filters_2=n_filters_2,
                                 n_filters_3=n_filters_3,
                                 kernel_size_1=kernel_size_1,
                                 kernel_size_2=kernel_size_2,
                                 kernel_size_3=kernel_size_3,
                                 dense_units=dense_units,
                                 dropout_rate=dropout_rate)
    
    # Compile with specified learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['binary_accuracy', f1_score]
    )
    
    # Setup callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    ]
    
    # Add model checkpoint if saving weights
    if save_weights:
        checkpoint_path = f"models/seq2point_{model_name}.weights.h5"
        os.makedirs("models", exist_ok=True)
        callbacks.append(ModelCheckpoint(checkpoint_path, monitor='val_loss', 
                                       save_best_only=True, save_weights_only=True))
        
    # --- ADD THIS SECTION ---
    from sklearn.utils.class_weight import compute_class_weight
    
    # Compute class weights for each appliance
    class_weights = {}
    for i in range(num_appliances):
        y_appliance = Y_train[:, i]
        classes = np.unique(y_appliance)
        if len(classes) > 1:  # Only if both classes exist
            weights = compute_class_weight('balanced', classes=classes, y=y_appliance)
            weight_dict = dict(zip(classes, weights))
            # Use the positive class weight for this appliance
            class_weights[i] = weight_dict.get(1, 1.0)
        else:
            class_weights[i] = 1.0
    
    print(f"Using balanced class weights: {class_weights}")
    # --- END OF SECTION ---

    # Train the model
    print("\nStarting training...")
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,  # <-- ADD THIS ARGUMENT
        verbose=1
    )
    
 #   # Train the model
 #   print("\nStarting training...")
 #   history = model.fit(
 #       X_train, Y_train,
 #       validation_data=(X_val, Y_val),
 #       epochs=NUM_EPOCHS,
 #       batch_size=BATCH_SIZE,
 #       callbacks=callbacks,
 #       verbose=1
 #   )
    
    # Evaluate final model
    if save_weights and os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
        print(f"Loaded best weights from: {checkpoint_path}")
    
    val_loss, val_acc, val_f1 = model.evaluate(X_val, Y_val, verbose=0)
    
    results = {
        'model_name': model_name,
        'val_loss': val_loss,
        'val_accuracy': val_acc,
        'val_f1_score': val_f1,
        'training_samples': X_train.shape[0],
        'validation_samples': X_val.shape[0]
    }
    
    print(f"\nFinal Results for {model_name}:")
    print(f"  Validation Loss: {val_loss:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f}")
    print(f"  Validation F1 Score: {val_f1:.4f}")
    
    return model, history, results

def plot_comparison_results(all_results, all_histories):
    """Create comparison plots for different training modes"""
    print("\nGenerating comparison plots...")
    
    # Create output directory
    plots_dir = Path('training_comparison')
    plots_dir.mkdir(exist_ok=True)
    
    # Plot 1: Training curves comparison
    plt.figure(figsize=(15, 10))
    
    # Loss curves
    plt.subplot(2, 2, 1)
    for model_name, history in all_histories.items():
        if history is not None:
            plt.plot(history.history['loss'], label=f'{model_name} - Train')
            plt.plot(history.history['val_loss'], label=f'{model_name} - Val', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Accuracy curves
    plt.subplot(2, 2, 2)
    for model_name, history in all_histories.items():
        if history is not None:
            plt.plot(history.history['binary_accuracy'], label=f'{model_name} - Train')
            plt.plot(history.history['val_binary_accuracy'], label=f'{model_name} - Val', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # F1 Score curves
    plt.subplot(2, 2, 3)
    for model_name, history in all_histories.items():
        if history is not None:
            plt.plot(history.history['f1_score'], label=f'{model_name} - Train')
            plt.plot(history.history['val_f1_score'], label=f'{model_name} - Val', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Training and Validation F1 Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Final metrics comparison bar chart
    plt.subplot(2, 2, 4)
    model_names = [r['model_name'] for r in all_results if r is not None]
    f1_scores = [r['val_f1_score'] for r in all_results if r is not None]
    accuracies = [r['val_accuracy'] for r in all_results if r is not None]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    plt.bar(x - width/2, f1_scores, width, label='F1 Score', alpha=0.8)
    plt.bar(x + width/2, accuracies, width, label='Accuracy', alpha=0.8)
    
    plt.xlabel('Training Mode')
    plt.ylabel('Score')
    plt.title('Final Validation Metrics Comparison')
    plt.xticks(x, model_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'training_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save results to JSON
    results_summary = {
        'comparison_date': str(Path().absolute()),
        'training_config': {
            'epochs': NUM_EPOCHS,
            'batch_size': BATCH_SIZE,
            'sequence_length': SEQUENCE_LENGTH
        },
        'results': {r['model_name']: r for r in all_results if r is not None}
    }
    
    with open(plots_dir / 'results_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print(f"Comparison plots saved to: {plots_dir}/")
    return results_summary

def load_optimized_hyperparameters():
    """Load optimized hyperparameters from hyperparameter_results.json if available"""
    results_file = 'hyperparameter_results.json'
    
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            best_params = results.get('best_params', {})
            
            # Map JSON parameter names to defaults
            optimized = {
                'filters_1': best_params.get('n_filters_1', DEFAULT_FILTERS_1),
                'filters_2': best_params.get('n_filters_2', DEFAULT_FILTERS_2),
                'filters_3': best_params.get('n_filters_3', DEFAULT_FILTERS_3),
                'kernel_1': best_params.get('kernel_size_1', DEFAULT_KERNEL_1),
                'kernel_2': best_params.get('kernel_size_2', DEFAULT_KERNEL_2),
                'kernel_3': best_params.get('kernel_size_3', DEFAULT_KERNEL_3),
                'dense_units': best_params.get('dense_units_1', DEFAULT_DENSE_UNITS),
                'dropout': best_params.get('dropout_rate', DEFAULT_DROPOUT_RATE),
                'learning_rate': best_params.get('learning_rate', DEFAULT_LEARNING_RATE)
            }
            
            print("✓ Loaded optimized hyperparameters from hyperparameter_results.json")
            print("  Best parameters found:")
            for param, value in best_params.items():
                print(f"    {param}: {value}")
            
            return optimized
            
        except Exception as e:
            print(f"⚠️  Could not load optimized parameters: {e}")
            return None
    
    return None

def main():
    """Main function with argument parsing for different training modes"""
    
    # Try to load optimized parameters from JSON
    optimized_params = load_optimized_hyperparameters()
    
    # Use optimized params as defaults, fall back to constants if not available
    default_filters_1 = optimized_params['filters_1'] if optimized_params else DEFAULT_FILTERS_1
    default_filters_2 = optimized_params['filters_2'] if optimized_params else DEFAULT_FILTERS_2
    default_filters_3 = optimized_params['filters_3'] if optimized_params else DEFAULT_FILTERS_3
    default_kernel_1 = optimized_params['kernel_1'] if optimized_params else DEFAULT_KERNEL_1
    default_kernel_2 = optimized_params['kernel_2'] if optimized_params else DEFAULT_KERNEL_2
    default_kernel_3 = optimized_params['kernel_3'] if optimized_params else DEFAULT_KERNEL_3
    default_dense_units = optimized_params['dense_units'] if optimized_params else DEFAULT_DENSE_UNITS
    default_dropout = optimized_params['dropout'] if optimized_params else DEFAULT_DROPOUT_RATE
    default_learning_rate = optimized_params['learning_rate'] if optimized_params else DEFAULT_LEARNING_RATE
    
    parser = argparse.ArgumentParser(description='NILM Seq2Point Training with Real/Synthetic Data Comparison')
    parser.add_argument('--mode', choices=TRAINING_MODES.keys(), default='real',
                       help='Training mode: ' + ', '.join([f'{k}: {v}' for k, v in TRAINING_MODES.items()]))
    parser.add_argument('--synthetic-type', choices=['balanced', 'random'], default='balanced',
                       help='Type of synthetic data to use')
    
    # Hyperparameter arguments (with optimized defaults if available)
    parser.add_argument('--filters-1', type=int, default=default_filters_1, help='Filters for 1st conv layer')
    parser.add_argument('--filters-2', type=int, default=default_filters_2, help='Filters for 2nd conv layer')
    parser.add_argument('--filters-3', type=int, default=default_filters_3, help='Filters for 3rd conv layer')
    parser.add_argument('--kernel-1', type=int, default=default_kernel_1, help='Kernel size for 1st conv layer')
    parser.add_argument('--kernel-2', type=int, default=default_kernel_2, help='Kernel size for 2nd conv layer')
    parser.add_argument('--kernel-3', type=int, default=default_kernel_3, help='Kernel size for 3rd conv layer')
    parser.add_argument('--dense-units', type=int, default=default_dense_units, help='Dense layer units')
    parser.add_argument('--dropout', type=float, default=default_dropout, help='Dropout rate')
    parser.add_argument('--learning-rate', type=float, default=default_learning_rate, help='Learning rate')
    
    args = parser.parse_args()
    
    print("="*80)
    print("NILM Seq2Point Training - Real vs Synthetic Data Comparison")
    print("="*80)
    print(f"Mode: {args.mode} - {TRAINING_MODES[args.mode]}")
    print(f"Synthetic data type: {args.synthetic_type}")
    
    # Check if model_arrays folder exists
    if not os.path.exists(MODEL_ARRAYS_FOLDER):
        print(f"\nERROR: {MODEL_ARRAYS_FOLDER} folder not found!")
        print("Please run preprocessing scripts (a, b) and optionally synthetic generation (c) first.")
        return
    
    all_results = []
    all_histories = {}
    
    if args.mode == 'real' or args.mode == 'compare':
        # Train with real data
        X_train, Y_train, X_val, Y_val = load_real_data(fast_mode=True)
        model, history, results = train_model_with_data(X_train, Y_train, X_val, Y_val, 'real_data',
                                                        n_filters_1=args.filters_1,
                                                        n_filters_2=args.filters_2,
                                                        n_filters_3=args.filters_3,
                                                        kernel_size_1=args.kernel_1,
                                                        kernel_size_2=args.kernel_2,
                                                        kernel_size_3=args.kernel_3,
                                                        dense_units=args.dense_units,
                                                        dropout_rate=args.dropout,
                                                        learning_rate=args.learning_rate)
        all_results.append(results)
        all_histories['Real Data'] = history
    
    if args.mode == 'synthetic' or args.mode == 'compare':
        # Train with synthetic data
        X_train, Y_train, X_val, Y_val = load_synthetic_data(args.synthetic_type)
        model, history, results = train_model_with_data(X_train, Y_train, X_val, Y_val, f'synthetic_{args.synthetic_type}',
                                                        n_filters_1=args.filters_1,
                                                        n_filters_2=args.filters_2,
                                                        n_filters_3=args.filters_3,
                                                        kernel_size_1=args.kernel_1,
                                                        kernel_size_2=args.kernel_2,
                                                        kernel_size_3=args.kernel_3,
                                                        dense_units=args.dense_units,
                                                        dropout_rate=args.dropout,
                                                        learning_rate=args.learning_rate)
        all_results.append(results)
        all_histories[f'Synthetic ({args.synthetic_type})'] = history
    
    if args.mode == 'augmented' or args.mode == 'compare':
        # Train with augmented data (real + synthetic)
        X_train, Y_train, X_val, Y_val = create_augmented_dataset()
        model, history, results = train_model_with_data(X_train, Y_train, X_val, Y_val, 'augmented_data',
                                                        n_filters_1=args.filters_1,
                                                        n_filters_2=args.filters_2,
                                                        n_filters_3=args.filters_3,
                                                        kernel_size_1=args.kernel_1,
                                                        kernel_size_2=args.kernel_2,
                                                        kernel_size_3=args.kernel_3,
                                                        dense_units=args.dense_units,
                                                        dropout_rate=args.dropout,
                                                        learning_rate=args.learning_rate)
        all_results.append(results)
        all_histories['Augmented (Real + Synthetic)'] = history
    
    # Generate comparison plots and summary
    if len(all_results) > 1:
        summary = plot_comparison_results(all_results, all_histories)
        
        print("\n" + "="*80)
        print("TRAINING COMPARISON SUMMARY")
        print("="*80)
        
        # Find best performing model
        valid_results = [r for r in all_results if r is not None]
        if valid_results:
            best_model = max(valid_results, key=lambda x: x['val_f1_score'])
            
            print("\nPERFORMANCE RANKING (by F1 Score):")
            sorted_results = sorted(valid_results, key=lambda x: x['val_f1_score'], reverse=True)
            for i, result in enumerate(sorted_results, 1):
                print(f"{i}. {result['model_name']}: F1={result['val_f1_score']:.4f}, Acc={result['val_accuracy']:.4f}")
            
            print(f"\n🏆 BEST MODEL: {best_model['model_name']}")
            print(f"   F1 Score: {best_model['val_f1_score']:.4f}")
            print(f"   Accuracy: {best_model['val_accuracy']:.4f}")
            print(f"   Training Samples: {best_model['training_samples']:,}")
    
    print("\n" + "="*80)
    print("Training completed successfully!")
    print("Check 'training_comparison/' folder for detailed results and plots.")
    print("="*80)

if __name__ == "__main__":
    main()