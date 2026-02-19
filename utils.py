"""
Utility functions for the threat detection system
"""
import numpy as np
import pandas as pd
import json
import pickle
import os
from datetime import datetime

def save_results(results_dict, filename='results.json'):
    """Save results to JSON file"""
    with open(filename, 'w') as f:
        json.dump(results_dict, f, indent=4, default=str)
    print(f"Results saved to {filename}")

def load_results(filename='results.json'):
    """Load results from JSON file"""
    with open(filename, 'r') as f:
        results = json.load(f)
    return results

def create_experiment_log(config_dict, metrics_dict, output_dir='logs'):
    """Create experiment log with timestamp"""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_data = {
        'timestamp': timestamp,
        'config': config_dict,
        'metrics': metrics_dict
    }
    
    filename = os.path.join(output_dir, f'experiment_{timestamp}.json')
    with open(filename, 'w') as f:
        json.dump(log_data, f, indent=4, default=str)
    
    print(f"Experiment log saved to {filename}")
    return filename

def calculate_statistics(data):
    """Calculate comprehensive statistics"""
    stats = {
        'mean': np.mean(data),
        'median': np.median(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75),
        'iqr': np.percentile(data, 75) - np.percentile(data, 25)
    }
    return stats

def print_summary(title, data_dict):
    """Print formatted summary"""
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80)
    
    for key, value in data_dict.items():
        if isinstance(value, float):
            print(f"{key:.<40} {value:.4f}")
        else:
            print(f"{key:.<40} {value}")
    
    print("=" * 80)

def get_top_anomalies(df, score_column, n=10):
    """Get top N anomalies based on scores"""
    return df.nsmallest(n, score_column)

def export_to_csv(df, filename, index=False):
    """Export dataframe to CSV with error handling"""
    try:
        df.to_csv(filename, index=index)
        print(f"Data exported to {filename}")
        return True
    except Exception as e:
        print(f"Error exporting to CSV: {e}")
        return False

def memory_usage_report(df):
    """Generate memory usage report for dataframe"""
    memory_usage = df.memory_usage(deep=True)
    total_memory = memory_usage.sum() / 1024**2  # Convert to MB
    
    print(f"\nMemory Usage Report:")
    print(f"Total: {total_memory:.2f} MB")
    print(f"\nPer Column:")
    for col, mem in memory_usage.items():
        print(f"  {col}: {mem / 1024**2:.2f} MB")

class ProgressTracker:
    """Simple progress tracker"""
    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = datetime.now()
    
    def update(self, step_name=""):
        self.current_step += 1
        progress = (self.current_step / self.total_steps) * 100
        elapsed = (datetime.now() - self.start_time).total_seconds()
        
        print(f"\n[{self.current_step}/{self.total_steps}] {step_name}")
        print(f"Progress: {progress:.1f}% | Elapsed: {elapsed:.1f}s")
    
    def complete(self):
        total_time = (datetime.now() - self.start_time).total_seconds()
        print(f"\n✓ Complete! Total time: {total_time:.1f}s")
