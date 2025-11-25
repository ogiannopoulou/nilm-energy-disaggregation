"""
HYSTERESIS THRESHOLD ANALYSIS
==============================

Implements ON-OFF thresholds with hysteresis to prevent flickering.
Hysteresis uses two thresholds: a higher one for turning ON and a lower one for turning OFF.
This prevents rapid state changes when the signal is near the threshold.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

def analyze_power_distribution(csv_file, appliances=['fridge', 'oven', 'hob', 'hob_2', 'boiler', 'washing_machine']):
    """Analyze power consumption distribution to find turn-on and turn-off points"""
    
    print(f"\n📊 Analyzing: {csv_file}")
    
    try:
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        
        analysis = {}
        for appliance in appliances:
            if appliance not in df.columns:
                continue
            
            power = df[appliance].values
            
            # Calculate statistics
            zero_count = np.sum(power == 0)
            nonzero_count = len(power) - zero_count
            total = len(power)
            on_ratio = nonzero_count / total
            
            # Get power stats when ON
            power_when_on = power[power > 0]
            if len(power_when_on) > 0:
                avg_power = np.mean(power_when_on)
                median_power = np.median(power_when_on)
                std_power = np.std(power_when_on)
                q25_power = np.percentile(power_when_on, 25)
                q75_power = np.percentile(power_when_on, 75)
                max_power = np.max(power_when_on)
                min_power = np.min(power_when_on)
            else:
                avg_power = median_power = std_power = 0
                q25_power = q75_power = max_power = min_power = 0
            
            analysis[appliance] = {
                'on_count': nonzero_count,
                'off_count': zero_count,
                'total': total,
                'on_ratio': float(on_ratio),
                'on_percentage': float(on_ratio * 100),
                'avg_power_when_on': float(avg_power),
                'median_power_when_on': float(median_power),
                'std_power_when_on': float(std_power),
                'q25_power': float(q25_power),
                'q75_power': float(q75_power),
                'max_power': float(max_power),
                'min_power': float(min_power)
            }
            
            print(f"  {appliance:<20}: ON={nonzero_count:>6} ({on_ratio*100:>5.1f}%) | " +
                  f"Power: {min_power:>7.1f}W - {max_power:>7.1f}W (med={median_power:>7.1f}W)")
        
        return analysis
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return None

def calculate_hysteresis_thresholds(on_ratio, avg_power, median_power, min_power, max_power, std_power):
    """
    Calculate ON and OFF thresholds with hysteresis.
    
    Hysteresis strategy:
    - ON threshold: Higher value (need strong signal to turn ON)
    - OFF threshold: Lower value (need weaker signal to turn OFF)
    - Hysteresis gap: Prevents flickering when signal fluctuates near threshold
    """
    
    # For appliances where we have power statistics
    if avg_power > 0 and median_power > 0:
        # Base thresholds on median power for more robust estimates
        on_threshold = median_power * 0.7  # 70% of typical power = ON threshold
        off_threshold = median_power * 0.3  # 30% of typical power = OFF threshold
        
        # Ensure gap between thresholds (hysteresis)
        if on_threshold - off_threshold < median_power * 0.2:  # Min gap of 20% median
            off_threshold = on_threshold - (median_power * 0.2)
    else:
        # Fallback: use heuristic based on usage pattern
        if on_ratio < 0.05:
            on_threshold = 0.25
            off_threshold = 0.15
        elif on_ratio < 0.1:
            on_threshold = 0.30
            off_threshold = 0.20
        elif on_ratio < 0.2:
            on_threshold = 0.40
            off_threshold = 0.25
        elif on_ratio < 0.4:
            on_threshold = 0.45
            off_threshold = 0.30
        elif on_ratio < 0.6:
            on_threshold = 0.50
            off_threshold = 0.35
        elif on_ratio < 0.8:
            on_threshold = 0.55
            off_threshold = 0.40
        else:
            on_threshold = 0.65
            off_threshold = 0.50
    
    return on_threshold, off_threshold

def main():
    """Main analysis"""
    
    print("="*100)
    print("🎯 HYSTERESIS THRESHOLD ANALYSIS - Finding ON/OFF Thresholds with Hysteresis")
    print("="*100)
    
    appliances = ['fridge', 'oven', 'hob', 'hob_2', 'boiler', 'washing_machine']
    
    # Files to analyze
    data_files = [
        'merged_training_set_data.csv',
        'merged_testing_set_test_set1_data.csv',
        'merged_testing_set_test_set2_data.csv',
        'merged_testing_set_test_set4_data.csv'
    ]
    
    all_analysis = {}
    combined_stats = {}
    
    # Analyze each file
    for file_name in data_files:
        if Path(file_name).exists():
            analysis = analyze_power_distribution(file_name, appliances)
            if analysis:
                all_analysis[file_name] = analysis
                
                # Combine statistics
                for appliance, stats in analysis.items():
                    if appliance not in combined_stats:
                        combined_stats[appliance] = {
                            'on': 0,
                            'total': 0,
                            'avg_power': 0,
                            'median_power': 0,
                            'max_power': -np.inf,
                            'min_power': np.inf,
                            'std_power': 0
                        }
                    combined_stats[appliance]['on'] += stats['on_count']
                    combined_stats[appliance]['total'] += stats['total']
                    combined_stats[appliance]['avg_power'] = max(
                        combined_stats[appliance]['avg_power'],
                        stats['avg_power_when_on']
                    )
                    combined_stats[appliance]['median_power'] = max(
                        combined_stats[appliance]['median_power'],
                        stats['median_power_when_on']
                    )
                    combined_stats[appliance]['max_power'] = max(
                        combined_stats[appliance]['max_power'],
                        stats['max_power']
                    )
                    combined_stats[appliance]['min_power'] = min(
                        combined_stats[appliance]['min_power'],
                        stats['min_power']
                    )
    
    if not all_analysis:
        print("\n❌ No data files found!")
        return
    
    # Calculate combined statistics and hysteresis thresholds
    print("\n" + "="*100)
    print("📊 HYSTERESIS THRESHOLDS (All Data)")
    print("="*100)
    print(f"{'Appliance':<20} {'ON Ratio':<12} {'OFF Threshold':<16} {'ON Threshold':<16} {'Hysteresis Gap':<14}")
    print("-" * 100)
    
    hysteresis_thresholds = {}
    
    for appliance in sorted(combined_stats.keys()):
        stats = combined_stats[appliance]
        on_ratio = stats['on'] / stats['total'] if stats['total'] > 0 else 0
        
        avg_power = stats['avg_power']
        median_power = stats['median_power']
        min_power = stats['min_power']
        max_power = stats['max_power']
        std_power = stats['std_power']
        
        on_threshold, off_threshold = calculate_hysteresis_thresholds(
            on_ratio, avg_power, median_power, min_power, max_power, std_power
        )
        
        hysteresis_gap = on_threshold - off_threshold
        
        hysteresis_thresholds[appliance] = {
            'off_threshold': float(on_threshold),    # Higher for ON
            'on_threshold': float(off_threshold),    # Lower for OFF
            'on_ratio': float(on_ratio),
            'hysteresis_gap': float(hysteresis_gap),
            'avg_power': float(avg_power),
            'median_power': float(median_power)
        }
        
        print(f"{appliance:<20} {on_ratio*100:>10.1f}% {off_threshold:>15.3f} {on_threshold:>15.3f} {hysteresis_gap:>13.3f}")
    
    # Print detailed explanation
    print("\n" + "="*100)
    print("💡 HOW TO USE HYSTERESIS THRESHOLDS")
    print("="*100)
    print("""
1. Use the LOWER threshold (on_threshold) when the signal is currently OFF
   → If power > on_threshold → State changes to ON

2. Use the HIGHER threshold (off_threshold) when the signal is currently ON
   → If power < off_threshold → State changes to OFF

3. This prevents flickering/bouncing when signal oscillates near the threshold

Example for fridge:
   - Currently OFF: Turn ON only if power > 0.3
   - Currently ON: Turn OFF only if power < 0.5
   - This 0.2 gap is the hysteresis band
    """)
    
    # Print thresholds in easy-to-use format
    print("\n" + "="*100)
    print("✅ HYSTERESIS THRESHOLDS FOR YOUR MODEL")
    print("="*100)
    print(f"{'Appliance':<20} {'LOWER (ON)':<16} {'HIGHER (OFF)':<16} {'Gap':<12}")
    print("-" * 100)
    
    for appliance in sorted(hysteresis_thresholds.keys()):
        data = hysteresis_thresholds[appliance]
        on_thresh = data['on_threshold']
        off_thresh = data['off_threshold']
        gap = data['hysteresis_gap']
        print(f"{appliance:<20} {on_thresh:>15.3f} {off_thresh:>15.3f} {gap:>11.3f}")
    
    # Save results
    results = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'method': 'power_distribution_with_hysteresis',
        'hysteresis_thresholds': hysteresis_thresholds,
        'usage_guide': {
            'description': 'Hysteresis thresholds prevent flickering with two different thresholds',
            'when_off': 'Turn ON if power > on_threshold (LOWER value)',
            'when_on': 'Turn OFF if power < off_threshold (HIGHER value)',
            'example': {
                'appliance': 'fridge',
                'on_threshold': 0.3,
                'off_threshold': 0.5,
                'description': 'Currently OFF: turn ON if power > 0.3. Currently ON: turn OFF if power < 0.5'
            }
        }
    }
    
    # Save to JSON
    output_file = 'threshold_recommendations_hysteresis.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*100)
    print(f"✅ Results saved to: {output_file}")
    print("="*100)
    
    # Print as code snippet
    print("\n💾 PYTHON CODE TO USE HYSTERESIS:")
    print("="*100)
    print("""
# Load thresholds
with open('threshold_recommendations_hysteresis.json') as f:
    data = json.load(f)
    thresholds = data['hysteresis_thresholds']

# During prediction
current_state = 0  # 0=OFF, 1=ON
predicted_power = model.predict(...)  # Get model prediction

for appliance in appliances:
    on_thresh = thresholds[appliance]['on_threshold']
    off_thresh = thresholds[appliance]['off_threshold']
    
    if current_state == 0:  # Currently OFF
        if predicted_power[appliance] > on_thresh:
            current_state = 1  # Turn ON
    else:  # Currently ON
        if predicted_power[appliance] < off_thresh:
            current_state = 0  # Turn OFF
    """)
    print("="*100)
    
    return hysteresis_thresholds

if __name__ == "__main__":
    thresholds = main()
