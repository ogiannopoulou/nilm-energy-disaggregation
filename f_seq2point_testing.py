import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout, Input, BatchNormalization, GlobalAveragePooling1D
import numpy as np
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix, precision_score, 
                           recall_score, roc_auc_score, precision_recall_curve, roc_curve)
from sklearn.preprocessing import StandardScaler
import os
import sys
import pandas as pd
import argparse
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime

# --- Configuration and Constants (Must match training script) ---
SEQUENCE_LENGTH = 299  # Fixed to match actual data
BATCH_SIZE = 512 
MODEL_ARRAYS_FOLDER = 'model_arrays'  # Use model_arrays instead of npz file
MODELS_FOLDER = 'models'  # Where training script saves models

# 🚀 Default hyperparameters (will be overridden by optimized values if available)
DEFAULT_FILTERS_1 = 24
DEFAULT_FILTERS_2 = 32
DEFAULT_FILTERS_3 = 48
DEFAULT_KERNEL_1 = 9
DEFAULT_KERNEL_2 = 7
DEFAULT_KERNEL_3 = 5
DEFAULT_DENSE_UNITS = 384
DEFAULT_DROPOUT_RATE = 0.2

# Load optimized hyperparameters if available
def load_optimized_hyperparameters():
    """Load optimized hyperparameters from hyperparameter_results.json if available"""
    results_file = 'hyperparameter_results.json'
    
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            best_params = results.get('best_params', {})
            
            if best_params:
                print("✓ Loaded optimized hyperparameters from hyperparameter_results.json")
                return best_params
        except Exception as e:
            print(f"⚠️  Could not load optimized parameters: {e}")
    
    return None

# Try to load optimized parameters
_optimized_params = load_optimized_hyperparameters()

if _optimized_params:
    DEFAULT_FILTERS_1 = _optimized_params.get('n_filters_1', DEFAULT_FILTERS_1)
    DEFAULT_FILTERS_2 = _optimized_params.get('n_filters_2', DEFAULT_FILTERS_2)
    DEFAULT_FILTERS_3 = _optimized_params.get('n_filters_3', DEFAULT_FILTERS_3)
    DEFAULT_KERNEL_1 = _optimized_params.get('kernel_size_1', DEFAULT_KERNEL_1)
    DEFAULT_KERNEL_2 = _optimized_params.get('kernel_size_2', DEFAULT_KERNEL_2)
    DEFAULT_KERNEL_3 = _optimized_params.get('kernel_size_3', DEFAULT_KERNEL_3)
    DEFAULT_DENSE_UNITS = _optimized_params.get('dense_units_1', DEFAULT_DENSE_UNITS)
    DEFAULT_DROPOUT_RATE = _optimized_params.get('dropout_rate', DEFAULT_DROPOUT_RATE)

# Available model types (must match training script d)
MODEL_TYPES = {
    'real': 'Model trained on real data only',
    'augmented': 'Model trained on real + synthetic data'
}

# The names of the appliances (optional). If this list
#  does not match the
# number of appliances found in the test arrays, names will be inferred
# from processed CSVs or generated as generic names.
APPLIANCE_NAMES = []


# --- Model Definition (Compatible with lightweight 3-layer architecture) ---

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
    
    # Output layer: sigmoid for multi-label binary classification
    output_layer = Dense(num_appliances, activation='sigmoid', name='appliance_states')(dense2)
    
    model = Model(inputs=input_layer, outputs=output_layer)
    return model

# --- Helper Functions ---

def find_available_models():
    """Find all available trained models in the models folder"""
    if not os.path.exists(MODELS_FOLDER):
        return []
    
    model_files = glob.glob(os.path.join(MODELS_FOLDER, 'seq2point_*.weights.h5'))
    available_models = []
    
    for model_file in model_files:
        # Extract model type from filename: seq2point_real_data.weights.h5 -> real_data
        model_name = os.path.basename(model_file).replace('seq2point_', '').replace('.weights.h5', '')
        available_models.append((model_name, model_file))
    
    return available_models

def load_test_data(test_set_number=1):
    """Load test data from model_arrays folder and apply StandardScaler"""
    print(f"Loading test data from '{MODEL_ARRAYS_FOLDER}' (test set {test_set_number})...")
    
    try:
        X_test = np.load(os.path.join(MODEL_ARRAYS_FOLDER, f'X_test_{test_set_number}.npy'))
        Y_test = np.load(os.path.join(MODEL_ARRAYS_FOLDER, f'Y_test_{test_set_number}.npy'))
        
        print(f"Test Data Loaded (UNSCALED) - X_test: {X_test.shape}, Y_test: {Y_test.shape}")
        print(f"  Mean: {X_test.mean():.2f}W, Std: {X_test.std():.2f}W")
        
        # 🔧 Apply StandardScaler
        print("\n🔧 Applying StandardScaler to test data...")
        original_shape = X_test.shape
        X_test_flat = X_test.reshape(-1, 1)
        
        scaler = StandardScaler()
        X_test_scaled = scaler.fit_transform(X_test_flat)
        X_test = X_test_scaled.reshape(original_shape)
        
        print(f"  ✅ After scaling:")
        print(f"  Mean: {X_test.mean():.6f}, Std: {X_test.std():.6f}")
        
        return X_test, Y_test
        
    except FileNotFoundError as e:
        print(f"ERROR: Test files not found: {e}", file=sys.stderr)
        return None, None

def get_appliance_names(num_appliances):
    """Determine appliance names dynamically"""
    if len(APPLIANCE_NAMES) == num_appliances:
        return APPLIANCE_NAMES
    
    # Try to read processed CSV to get _STATE column order
    processed_csv = os.path.join('processed_data', 'processed_train.csv')
    if os.path.exists(processed_csv):
        try:
            df_proc = pd.read_csv(processed_csv, index_col=0, parse_dates=True)
            state_cols = [c.replace('_STATE', '') for c in df_proc.columns if c.endswith('_STATE')]
            if len(state_cols) == num_appliances:
                return state_cols
        except Exception:
            pass
    
    # Fallback to generic names
    return [f'appliance_{i+1}' for i in range(num_appliances)]

def detect_model_appliances(model_path, model_name,
                           n_filters_1=DEFAULT_FILTERS_1,
                           n_filters_2=DEFAULT_FILTERS_2,
                           n_filters_3=DEFAULT_FILTERS_3,
                           kernel_size_1=DEFAULT_KERNEL_1,
                           kernel_size_2=DEFAULT_KERNEL_2,
                           kernel_size_3=DEFAULT_KERNEL_3,
                           dense_units=DEFAULT_DENSE_UNITS,
                           dropout_rate=DEFAULT_DROPOUT_RATE):
    """Detect the number of appliances a model was trained for"""
    try:
        # Both real and augmented models should use 6 appliances
        if model_name in ['real_data', 'augmented_data']:
            return 6
        
        # For any other models, try to detect from weights file
        input_shape = (100, 1)
        
        for num_apps in [6, 2]:  # Try 6 first (most likely), then 2
            try:
                temp_model = build_seq2point_model(input_shape, num_apps,
                                                  n_filters_1=n_filters_1,
                                                  n_filters_2=n_filters_2,
                                                  n_filters_3=n_filters_3,
                                                  kernel_size_1=kernel_size_1,
                                                  kernel_size_2=kernel_size_2,
                                                  kernel_size_3=kernel_size_3,
                                                  dense_units=dense_units,
                                                  dropout_rate=dropout_rate)
                temp_model.load_weights(model_path)
                return num_apps
            except Exception:
                continue
        
        # Default fallback
        return 6
        
    except Exception as e:
        print(f"WARNING: Could not detect appliances for {model_name}, defaulting to 6: {e}")
        return 6

def evaluate_single_model(model_path, model_name, test_set_number=1,
                         n_filters_1=DEFAULT_FILTERS_1,
                         n_filters_2=DEFAULT_FILTERS_2,
                         n_filters_3=DEFAULT_FILTERS_3,
                         kernel_size_1=DEFAULT_KERNEL_1,
                         kernel_size_2=DEFAULT_KERNEL_2,
                         kernel_size_3=DEFAULT_KERNEL_3,
                         dense_units=DEFAULT_DENSE_UNITS,
                         dropout_rate=DEFAULT_DROPOUT_RATE):
    """Evaluate a single model and return results"""
    
    print(f"\n{'='*80}")
    print(f"EVALUATING MODEL: {model_name}")
    print(f"Model Path: {model_path}")
    print(f"{'='*80}")
    
    # 1. Load test data
    if not os.path.exists(MODEL_ARRAYS_FOLDER):
        print(f"ERROR: {MODEL_ARRAYS_FOLDER} folder not found!", file=sys.stderr)
        return None
    
    X_test, Y_test = load_test_data(test_set_number)
    if X_test is None:
        return None
    
    # 2. Detect model's expected number of appliances
    model_num_appliances = detect_model_appliances(model_path, model_name,
                                                   n_filters_1=n_filters_1,
                                                   n_filters_2=n_filters_2,
                                                   n_filters_3=n_filters_3,
                                                   kernel_size_1=kernel_size_1,
                                                   kernel_size_2=kernel_size_2,
                                                   kernel_size_3=kernel_size_3,
                                                   dense_units=dense_units,
                                                   dropout_rate=dropout_rate)
    print(f"Detected model appliances: {model_num_appliances}")
    
    # 3. Adjust test data if needed
    input_shape = X_test.shape[1:]  # Should be (100, 1)
    test_num_appliances = Y_test.shape[-1]
    
    if model_num_appliances != test_num_appliances:
        print(f"WARNING: Model expects {model_num_appliances} appliances but test data has {test_num_appliances}")
        if model_num_appliances < test_num_appliances:
            # Use only the first N appliances from test data
            Y_test = Y_test[:, :model_num_appliances]
            print(f"Using first {model_num_appliances} appliances from test data")
        else:
            # Pad test data with zeros (though this is unlikely)
            pad_width = ((0, 0), (0, model_num_appliances - test_num_appliances))
            Y_test = np.pad(Y_test, pad_width, mode='constant', constant_values=0)
            print(f"Padded test data to {model_num_appliances} appliances")
    
    Y_true = Y_test
    num_appliances = model_num_appliances
    
    print(f"Input Shape: {input_shape}, Number of Appliances: {num_appliances}")
    
    # 4. Get appliance names
    appliance_names = get_appliance_names(num_appliances)
    print(f"Appliance Names: {appliance_names}")
    
    # 5. Build and load model
    model = build_seq2point_model(input_shape, num_appliances,
                                 n_filters_1=n_filters_1,
                                 n_filters_2=n_filters_2,
                                 n_filters_3=n_filters_3,
                                 kernel_size_1=kernel_size_1,
                                 kernel_size_2=kernel_size_2,
                                 kernel_size_3=kernel_size_3,
                                 dense_units=dense_units,
                                 dropout_rate=dropout_rate)
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model weights file '{model_path}' not found!", file=sys.stderr)
        return None
    
    print(f"Loading weights from: {model_path}")
    try:
        model.load_weights(model_path)
    except Exception as e:
        print(f"ERROR evaluating {model_name}: {e}")
        return None
    
    # 5. Generate predictions
    print("Generating predictions on test set...")
    Y_pred_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    Y_pred_binary = (Y_pred_proba >= 0.5).astype(int)
    
    # 6. Calculate Metrics
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")

    # Overall Metrics
    overall_f1_macro = f1_score(Y_true, Y_pred_binary, average='macro', zero_division=0)
    overall_accuracy = accuracy_score(Y_true.flatten(), Y_pred_binary.flatten())
    
    print(f"OVERALL F1 MACRO SCORE: {overall_f1_macro:.4f}")
    print(f"OVERALL ACCURACY: {overall_accuracy:.4f}")
    print(f"Target Criteria: F1 >= 0.75, Per-appliance Accuracy >= 80%")
    print("-" * 60)
    
    # Per-Appliance Metrics
    print("\nPER-APPLIANCE METRICS:")
    per_app_results = []
    
    for i, app_name in enumerate(appliance_names):
        y_true_app = Y_true[:, i]
        y_pred_app = Y_pred_binary[:, i]
        
        app_accuracy = accuracy_score(y_true_app, y_pred_app)
        app_f1 = f1_score(y_true_app, y_pred_app, pos_label=1, zero_division=0)
        
        # Confusion Matrix
        try:
            tn, fp, fn, tp = confusion_matrix(y_true_app, y_pred_app, labels=[0, 1]).ravel()
        except ValueError:
            # Handle case where one class is missing
            unique_true = np.unique(y_true_app)
            unique_pred = np.unique(y_pred_app)
            if len(unique_true) == 1 and len(unique_pred) == 1:
                if unique_true[0] == 0 and unique_pred[0] == 0:
                    tn, fp, fn, tp = len(y_true_app), 0, 0, 0
                elif unique_true[0] == 1 and unique_pred[0] == 1:
                    tn, fp, fn, tp = 0, 0, 0, len(y_true_app)
                else:
                    tn, fp, fn, tp = 0, len(y_true_app), 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, 0
        
        status = "PASS" if app_accuracy >= 0.8 else "FAIL"
        
        print(f"[{app_name.upper()} - {status}]")
        print(f"  Accuracy: {app_accuracy:.4f}")
        print(f"  F1 Score: {app_f1:.4f}")
        print(f"  Confusion Matrix (TN/FP/FN/TP): {tn}/{fp}/{fn}/{tp}")
        print("-" * 40)
        
        per_app_results.append({
            'appliance': app_name,
            'accuracy': app_accuracy,
            'f1_score': app_f1,
            'passed': app_accuracy >= 0.8
        })
    
    # Summary
    all_accuracy_passed = all(r['passed'] for r in per_app_results)
    f1_passed = overall_f1_macro >= 0.75
    
    print(f"\nSUMMARY:")
    print(f"  F1 Macro Score: {overall_f1_macro:.4f} - {'PASS' if f1_passed else 'FAIL'}")
    print(f"  Per-appliance Accuracy: {'PASS' if all_accuracy_passed else 'FAIL'}")
    
    overall_passed = f1_passed and all_accuracy_passed
    print(f"\nOVERALL RESULT: {'✓ PASS' if overall_passed else '✗ FAIL'}")
    
    # Return results dictionary
    return {
        'model_name': model_name,
        'overall_f1_macro': overall_f1_macro,
        'overall_accuracy': overall_accuracy,
        'per_appliance_results': per_app_results,
        'f1_passed': f1_passed,
        'accuracy_passed': all_accuracy_passed,
        'overall_passed': overall_passed,
        'test_samples': len(Y_true)
    }

def compare_all_models(test_set_number=1,
                      n_filters_1=DEFAULT_FILTERS_1,
                      n_filters_2=DEFAULT_FILTERS_2,
                      n_filters_3=DEFAULT_FILTERS_3,
                      kernel_size_1=DEFAULT_KERNEL_1,
                      kernel_size_2=DEFAULT_KERNEL_2,
                      kernel_size_3=DEFAULT_KERNEL_3,
                      dense_units=DEFAULT_DENSE_UNITS,
                      dropout_rate=DEFAULT_DROPOUT_RATE):
    """Evaluate all available trained models and compare results"""
    
    print("="*80)
    print("NILM MODEL COMPARISON - Testing All Trained Models")
    print("="*80)
    
    # Find available models
    available_models = find_available_models()
    
    if not available_models:
        print("ERROR: No trained models found!")
        print(f"Please ensure you have run training script 'd' first.")
        print(f"Expected location: {MODELS_FOLDER}/seq2point_*.weights.h5")
        return
    
    print(f"Found {len(available_models)} trained models:")
    for model_name, model_path in available_models:
        print(f"  - {model_name}")
    
    # Evaluate each model
    all_results = []
    
    for model_name, model_path in available_models:
        try:
            results = evaluate_single_model(model_path, model_name, test_set_number,
                                           n_filters_1=n_filters_1,
                                           n_filters_2=n_filters_2,
                                           n_filters_3=n_filters_3,
                                           kernel_size_1=kernel_size_1,
                                           kernel_size_2=kernel_size_2,
                                           kernel_size_3=kernel_size_3,
                                           dense_units=dense_units,
                                           dropout_rate=dropout_rate)
            if results:
                all_results.append(results)
        except Exception as e:
            print(f"ERROR evaluating {model_name}: {e}")
            continue
    
    if not all_results:
        print("ERROR: No models could be evaluated successfully!")
        return
    
    # Print comparison summary
    print(f"\n{'='*80}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    # Sort by F1 score (primary metric)
    sorted_results = sorted(all_results, key=lambda x: x['overall_f1_macro'], reverse=True)
    
    print(f"{'Rank':<4} {'Model Name':<25} {'F1 Score':<10} {'Accuracy':<10} {'Status':<10}")
    print("-" * 70)
    
    for i, result in enumerate(sorted_results, 1):
        status = "PASS" if result['overall_passed'] else "FAIL"
        print(f"{i:<4} {result['model_name']:<25} {result['overall_f1_macro']:<10.4f} "
              f"{result['overall_accuracy']:<10.4f} {status:<10}")
    
    # Best model
    best_model = sorted_results[0]
    print(f"\n🏆 BEST MODEL: {best_model['model_name']}")
    print(f"   F1 Score: {best_model['overall_f1_macro']:.4f}")
    print(f"   Overall Accuracy: {best_model['overall_accuracy']:.4f}")
    print(f"   Status: {'✓ PASS' if best_model['overall_passed'] else '✗ FAIL'}")
    
    return all_results

def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(description='NILM Seq2Point Model Testing')
    parser.add_argument('--model', choices=list(MODEL_TYPES.keys()) + ['all'], 
                       default='all', help='Model type to test (or "all" to test all available models)')
    parser.add_argument('--test-set', type=int, choices=[1, 2, 3], default=1,
                       help='Test set number to use (1, 2, or 3)')
    
    # Hyperparameter arguments
    parser.add_argument('--filters-1', type=int, default=DEFAULT_FILTERS_1, help='Filters for 1st conv layer')
    parser.add_argument('--filters-2', type=int, default=DEFAULT_FILTERS_2, help='Filters for 2nd conv layer')
    parser.add_argument('--filters-3', type=int, default=DEFAULT_FILTERS_3, help='Filters for 3rd conv layer')
    parser.add_argument('--kernel-1', type=int, default=DEFAULT_KERNEL_1, help='Kernel size for 1st conv layer')
    parser.add_argument('--kernel-2', type=int, default=DEFAULT_KERNEL_2, help='Kernel size for 2nd conv layer')
    parser.add_argument('--kernel-3', type=int, default=DEFAULT_KERNEL_3, help='Kernel size for 3rd conv layer')
    parser.add_argument('--dense-units', type=int, default=DEFAULT_DENSE_UNITS, help='Dense layer units')
    parser.add_argument('--dropout', type=float, default=DEFAULT_DROPOUT_RATE, help='Dropout rate')
    
    args = parser.parse_args()
    
    print("="*80)
    print("NILM Seq2Point Model Testing")
    print("="*80)
    print(f"Test mode: {args.model}")
    print(f"Test set: {args.test_set}")
    
    if args.model == 'all':
        # Test all available models
        compare_all_models(args.test_set,
                          n_filters_1=args.filters_1,
                          n_filters_2=args.filters_2,
                          n_filters_3=args.filters_3,
                          kernel_size_1=args.kernel_1,
                          kernel_size_2=args.kernel_2,
                          kernel_size_3=args.kernel_3,
                          dense_units=args.dense_units,
                          dropout_rate=args.dropout)
    else:
        # Test specific model
        model_path = os.path.join(MODELS_FOLDER, f'seq2point_{args.model}.weights.h5')
        
        if not os.path.exists(model_path):
            print(f"ERROR: Model file not found: {model_path}")
            print("Available models:")
            available_models = find_available_models()
            if available_models:
                for model_name, _ in available_models:
                    print(f"  - {model_name}")
            else:
                print("  No trained models found. Please run training script first.")
            return
        
        results = evaluate_single_model(model_path, args.model, args.test_set,
                                       n_filters_1=args.filters_1,
                                       n_filters_2=args.filters_2,
                                       n_filters_3=args.filters_3,
                                       kernel_size_1=args.kernel_1,
                                       kernel_size_2=args.kernel_2,
                                       kernel_size_3=args.kernel_3,
                                       dense_units=args.dense_units,
                                       dropout_rate=args.dropout)
        
        if results:
            print(f"\n🎯 FINAL RESULT: {'✓ PASS' if results['overall_passed'] else '✗ FAIL'}")

if __name__ == "__main__":
    main()