#!/usr/bin/env python3
"""
Test script for iterative conformal interval narrowing mechanism.
This demonstrates the new functionality where counterfactuals are generated
with progressively narrowing conformal intervals.
"""

import sys
import os
import warnings

os.environ['TF_USE_LEGACY_KERAS'] = 'True'
warnings.filterwarnings('ignore')

sys.path.append('./src')

from pipeline import CounterfactualPipeline

def main():
    print("="*80)
    print("TESTING ITERATIVE CONFORMAL INTERVAL NARROWING")
    print("="*80)
    print()
    print("This test will:")
    print("  1. Generate synthetic time series data")
    print("  2. Train a GRU forecasting model")
    print("  3. Generate counterfactuals with iterative narrowing:")
    print("     - Start with initial conformal interval W0")
    print("     - Narrow by 1% each side for 5 iterations")
    print("     - Plot results after each narrowing step")
    print()
    print("="*80)
    print()
    
    # Initialize pipeline
    pipeline = CounterfactualPipeline(random_state=42)
    
    # Run complete pipeline with smaller dataset for faster testing
    results = pipeline.run_complete_pipeline(
        n_series=100,           # Smaller dataset for testing
        length=80,              # Length of each series
        back_horizon=20,        # Input time steps
        horizon=5,              # Forecast steps
        model_names=['gru'],    # Just GRU for faster testing
        desired_change=0.3,     # 30% change in predictions
        n_cf_samples=3          # Only 3 samples to see all plots
    )
    
    print()
    print("="*80)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("="*80)
    print()
    print("Check the plots above to see the iterative narrowing process.")
    print("Each sample shows 5 narrowing iterations with progressively")
    print("tighter conformal interval constraints.")
    print()
    
    # Print narrowing history for first sample
    narrowing_history = results['counterfactuals']['gru']['ForecastCF']['metadata']['narrowing_history']
    if narrowing_history and len(narrowing_history) > 0:
        print("Narrowing History for Sample 0:")
        print("-" * 80)
        history = narrowing_history[0]
        for i, interval in enumerate(history['conformal_intervals']):
            print(f"Iteration {i+1}:")
            print(f"  Target:   [{interval['target_lower']:.4f}, {interval['target_upper']:.4f}]")
            print(f"  Achieved: [{interval['achieved_lower']:.4f}, {interval['achieved_upper']:.4f}]")
            print(f"  Loss:     {history['losses'][i]:.4f}")
            print()

if __name__ == "__main__":
    main()

