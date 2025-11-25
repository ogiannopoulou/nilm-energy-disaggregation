"""
Convert Unscaled Thresholds to Scaled Space
=============================================

This script converts the hysteresis thresholds from unscaled (Watts) 
to scaled space (RobustScaler format) for use with scaled synthetic data.

The synthetic data uses processed_data/processed_train.csv which is scaled with:
  x_scaled = (x - median) / IQR
  
where IQR = Q3 - Q1 (75th percentile - 25th percentile)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def calculate_scaler_params():
    """
    Calculate RobustScaler parameters (median and IQR) from raw data.
    These are needed to convert thresholds to scaled space.
    """
    print("📊 Calculating RobustScaler parameters from raw data...")
    
    # Load raw merged data
    raw_files = [
        'merged_training_set_data.csv',
        'merged_testing_set_test_set1_data.csv',
        'merged_testing_set_test_set2_data.csv',
        'merged_testing_set_test_set4_data.csv'
    ]
    
    appliances = ['boiler', 'fridge', 'hob', 'hob_2', 'oven', 'washing_machine', 'house']
    scaler_params = {}
    
    # Combine all data to calculate percentiles (as preprocessing does)
    combined_data = {}
    for appliance in appliances:
        combined_data[appliance] = []
    
    for file_name in raw_files:
        if Path(file_name).exists():
            df = pd.read_csv(file_name, index_col=0, parse_dates=True)
            for appliance in appliances:
                if appliance in df.columns:
                    combined_data[appliance].extend(df[appliance].values.tolist())
    
    # Calculate median and IQR for each appliance
    for appliance in appliances:
        values = np.array(combined_data[appliance])
        
        # Remove NaN values
        values = values[~np.isnan(values)]
        
        # Calculate statistics
        median = np.median(values)
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        
        # Avoid division by zero
        if iqr == 0:
            iqr = 1.0
        
        scaler_params[appliance] = {
            'median': float(median),
            'q1': float(q1),
            'q3': float(q3),
            'iqr': float(iqr)
        }
        
        print(f"  {appliance:<20}: median={median:>8.2f}W, Q1={q1:>8.2f}W, Q3={q3:>8.2f}W, IQR={iqr:>8.2f}W")
    
    return scaler_params


def convert_thresholds_to_scaled(unscaled_thresholds, scaler_params):
    """
    Convert unscaled thresholds to scaled space.
    
    Formula: x_scaled = (x - median) / IQR
    """
    print("\n🔄 Converting thresholds to scaled space...")
    
    scaled_thresholds = {}
    
    for appliance, unscaled in unscaled_thresholds.items():
        if appliance not in scaler_params:
            print(f"  ⚠️ Skipping {appliance} - not in scaler params")
            continue
        
        params = scaler_params[appliance]
        median = params['median']
        iqr = params['iqr']
        
        # Convert thresholds
        on_threshold_scaled = (unscaled['on_threshold'] - median) / iqr
        off_threshold_scaled = (unscaled['off_threshold'] - median) / iqr
        
        scaled_thresholds[appliance] = {
            'on_threshold_scaled': float(on_threshold_scaled),
            'off_threshold_scaled': float(off_threshold_scaled),
            'on_threshold_unscaled': float(unscaled['on_threshold']),
            'off_threshold_unscaled': float(unscaled['off_threshold']),
            'median': median,
            'iqr': iqr,
            'on_ratio': unscaled.get('on_ratio', 0),
            'hysteresis_gap': unscaled.get('hysteresis_gap', 0)
        }
        
        print(f"  {appliance:<20}:")
        print(f"    ON  threshold: {unscaled['on_threshold']:>8.2f}W → {on_threshold_scaled:>7.4f} (scaled)")
        print(f"    OFF threshold: {unscaled['off_threshold']:>8.2f}W → {off_threshold_scaled:>7.4f} (scaled)")
    
    return scaled_thresholds


def main():
    """Main execution"""
    print("=" * 90)
    print("🔧 THRESHOLD SCALING CONVERTER")
    print("=" * 90)
    
    # Load unscaled thresholds
    threshold_file = 'threshold_recommendations_hysteresis.json'
    if not Path(threshold_file).exists():
        print(f"❌ Error: {threshold_file} not found!")
        return
    
    print(f"\n📖 Loading unscaled thresholds from {threshold_file}...")
    with open(threshold_file, 'r') as f:
        data = json.load(f)
        unscaled_thresholds = data['hysteresis_thresholds']
    
    print(f"✅ Loaded thresholds for {len(unscaled_thresholds)} appliances")
    
    # Calculate scaler parameters
    scaler_params = calculate_scaler_params()
    
    # Convert thresholds to scaled space
    scaled_thresholds = convert_thresholds_to_scaled(unscaled_thresholds, scaler_params)
    
    # Save scaled thresholds
    output_file = 'threshold_recommendations_hysteresis_scaled.json'
    output_data = {
        'analysis_date': data.get('analysis_date', ''),
        'method': 'hysteresis_thresholds_in_scaled_space',
        'description': 'Thresholds converted from Watts to RobustScaler scaled values',
        'scaler_info': {
            'method': 'RobustScaler',
            'formula': '(x - median) / IQR',
            'fitted_on': 'merged_training_set_data.csv (combined with test sets)'
        },
        'scaler_params': scaler_params,
        'hysteresis_thresholds_scaled': scaled_thresholds
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✅ Scaled thresholds saved to: {output_file}")
    
    # Print summary
    print("\n" + "=" * 90)
    print("📊 CONVERSION SUMMARY")
    print("=" * 90)
    print(f"\n✅ Successfully converted {len(scaled_thresholds)} appliances")
    print(f"✅ Original file: {threshold_file}")
    print(f"✅ Scaled file: {output_file}")
    
    print("\n💡 Usage in synthetic data generation:")
    print("  1. Load scaled thresholds: threshold_recommendations_hysteresis_scaled.json")
    print("  2. Use 'on_threshold_scaled' and 'off_threshold_scaled'")
    print("  3. Compare with scaled power values from processed_data/")
    
    print("\n📈 Example (Fridge):")
    if 'fridge' in scaled_thresholds:
        fridge = scaled_thresholds['fridge']
        print(f"  Unscaled ON:  {fridge['on_threshold_unscaled']:>8.2f}W")
        print(f"  Scaled ON:    {fridge['on_threshold_scaled']:>8.4f}")
        print(f"  Unscaled OFF: {fridge['off_threshold_unscaled']:>8.2f}W")
        print(f"  Scaled OFF:   {fridge['off_threshold_scaled']:>8.4f}")
        print(f"  IQR: {fridge['iqr']:>8.2f}W")
        print(f"  Median: {fridge['median']:>8.2f}W")
    
    print("\n" + "=" * 90)


if __name__ == "__main__":
    main()
