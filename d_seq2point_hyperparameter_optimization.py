import optuna
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import sys
import os
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# --- Configuration ---
SEQUENCE_LENGTH = 299
MODEL_ARRAYS_FOLDER = 'model_arrays'
HYPERPARAMETER_RESULTS_FILE = 'hyperparameter_results.json'

def load_training_data():
    """Load training and validation data with StandardScaler"""
    print("Loading training and validation data...")
    
    X_train = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'X_train.npy'))
    Y_train = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'Y_train.npy'))
    X_val = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'X_val.npy'))
    Y_val = np.load(os.path.join(MODEL_ARRAYS_FOLDER, 'Y_val.npy'))
    
    print(f"Original data - X_train: {X_train.shape}, X_val: {X_val.shape}")
    print(f"  Mean: {X_train.mean():.2f}W, Std: {X_train.std():.2f}W")
    
    # 🔧 IMPORTANT: Scale BEFORE sampling (fit scaler on full dataset)
    print("\n🔧 Applying StandardScaler (on FULL dataset)...")
    original_train_shape = X_train.shape
    original_val_shape = X_val.shape
    
    # Fit scaler on FULL training data
    X_train_flat = X_train.reshape(-1, 1)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_train = X_train_scaled.reshape(original_train_shape)
    
    # Scale validation with same scaler
    X_val_flat = X_val.reshape(-1, 1)
    X_val = scaler.transform(X_val_flat).reshape(original_val_shape)
    
    print(f"  ✅ After scaling (full dataset):")
    print(f"  Train - Mean: {X_train.mean():.6f}, Std: {X_train.std():.6f}")
    print(f"  Val   - Mean: {X_val.mean():.6f}, Std: {X_val.std():.6f}")
    
    # 🔧 MEMORY OPTIMIZATION: Sample AFTER scaling for faster hyperparameter optimization
    # Use 20% of training data to reduce memory pressure
    print(f"\n🔧 Sampling 20% of data for faster optimization...")
    sample_indices = np.random.choice(len(X_train), size=int(len(X_train)*0.2), replace=False)
    X_train = X_train[sample_indices]
    Y_train = Y_train[sample_indices]
    
    # Use 20% of validation data
    val_indices = np.random.choice(len(X_val), size=int(len(X_val)*0.2), replace=False)
    X_val = X_val[val_indices]
    Y_val = Y_val[val_indices]
    
    print(f"  Sampled data - X_train: {X_train.shape}, X_val: {X_val.shape}")
    print(f"  Train - Mean: {X_train.mean():.6f}, Std: {X_train.std():.6f}")
    print(f"  Val   - Mean: {X_val.mean():.6f}, Std: {X_val.std():.6f}")
    
    return X_train, Y_train, X_val, Y_val

def build_seq2point_model_hyperopt(trial, input_shape, num_appliances):
    """Build model with hyperparameters suggested by Optuna"""
    
    # Hyperparameters to optimize (lightweight version)
    n_filters_1 = trial.suggest_int('n_filters_1', 16, 32, step=8)
    n_filters_2 = trial.suggest_int('n_filters_2', 24, 48, step=8)
    n_filters_3 = trial.suggest_int('n_filters_3', 32, 64, step=8)
    
    kernel_size_1 = trial.suggest_int('kernel_size_1', 8, 10, step=2)
    kernel_size_2 = trial.suggest_int('kernel_size_2', 6, 8, step=2)
    kernel_size_3 = trial.suggest_int('kernel_size_3', 4, 6, step=2)
    
    dense_units_1 = trial.suggest_int('dense_units_1', 256, 512, step=128)
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.3, step=0.1)
    
    # Build model with suggested hyperparameters (lightweight version)
    input_layer = Input(shape=input_shape, name='aggregate_input')
    
    # Reduced number of convolutional layers FROM 5 TO 3
    conv1 = Conv1D(filters=n_filters_1, kernel_size=kernel_size_1, activation='relu', padding='valid')(input_layer)
    conv2 = Conv1D(filters=n_filters_2, kernel_size=kernel_size_2, activation='relu', padding='valid')(conv1)
    conv3 = Conv1D(filters=n_filters_3, kernel_size=kernel_size_3, activation='relu', padding='valid')(conv2)
    
    # Simplified dense layers
    flat = Flatten()(conv3)
    dense1 = Dense(dense_units_1, activation='relu')(flat)
    dense1 = Dropout(dropout_rate)(dense1)
    dense2 = dense1  # For compatibility with output layer
    
    # Output layer
    output_layer = Dense(num_appliances, activation='sigmoid', name='appliance_states')(dense2)
    
    model = Model(inputs=input_layer, outputs=output_layer)
    return model

def objective(trial, X_train, Y_train, X_val, Y_val):
    """Objective function for Optuna optimization"""
    
    # Use pre-loaded data (passed as parameter to avoid reloading)
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_appliances = Y_train.shape[1]
    
    print(f"\n🔄 Trial {trial.number + 1} starting...")
    
    # Suggest hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])  # Reduced from [128, 256, 512]
    print(f"  LR: {learning_rate:.6f}, Batch: {batch_size}")
    
    # Build model
    model = build_seq2point_model_hyperopt(trial, input_shape, num_appliances)
    
    # Calculate class weights to handle imbalance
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
    
    print(f"Class weights calculated: {class_weights}")
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Training callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=2,  # Faster stopping
        restore_best_weights=True,
        verbose=0
    )
    
    # Train model
    try:
        print(f"  Training...")
        history = model.fit(
            X_train, Y_train,
            batch_size=batch_size,
            epochs=5,  # Reduced from 10 for faster optimization with early stopping
            validation_data=(X_val, Y_val),
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Get best validation loss
        best_val_loss = min(history.history['val_loss'])
        print(f"  ✅ Trial {trial.number + 1} completed! Best val loss: {best_val_loss:.6f}")
        return best_val_loss
        
    except Exception as e:
        print(f"Trial failed: {e}")
        return float('inf')

def run_hyperparameter_optimization(n_trials=5):
    """Run hyperparameter optimization using Optuna"""
    
    # Load and scale data ONCE before optimization
    print("\n" + "="*50)
    print("LOADING AND SCALING DATA")
    print("="*50)
    X_train, Y_train, X_val, Y_val = load_training_data()
    
    print("\nStarting hyperparameter optimization...")
    print(f"Number of trials: {n_trials}")
    
    # Create study
    study = optuna.create_study(direction='minimize')
    
    # Run optimization - pass data to objective function
    study.optimize(lambda trial: objective(trial, X_train, Y_train, X_val, Y_val), n_trials=n_trials)
    
    # Get best parameters
    best_params = study.best_params
    best_value = study.best_value
    
    print("\n" + "="*50)
    print("HYPERPARAMETER OPTIMIZATION RESULTS")
    print("="*50)
    print(f"Best validation loss: {best_value:.6f}")
    print("Best parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    
    # Save results
    results = {
        'best_params': best_params,
        'best_value': float(best_value),
        'n_trials': n_trials,
        'all_trials': []
    }
    
    # Save trial history
    for trial in study.trials:
        trial_data = {
            'number': trial.number,
            'value': trial.value if trial.value is not None else float('inf'),
            'params': trial.params,
            'state': str(trial.state)
        }
        results['all_trials'].append(trial_data)
    
    # Save to file
    with open(HYPERPARAMETER_RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {HYPERPARAMETER_RESULTS_FILE}")
    
    return best_params, best_value

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Hyperparameter optimization for Seq2Point NILM model')
    parser.add_argument('--trials', type=int, default=10, help='Number of optimization trials')
    
    args = parser.parse_args()
    
    # Run hyperparameter optimization
    best_params, best_value = run_hyperparameter_optimization(n_trials=args.trials)
    
    print("\n" + "="*50)
    print("HYPERPARAMETER OPTIMIZATION COMPLETED")
    print("="*50)
    print("Next steps:")
    print("1. Use the best parameters in the seq2point training script")
